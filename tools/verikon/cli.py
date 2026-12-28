"""Command-line entry point for the universal `hepqual` qualification harness."""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .adapters import load_adapters_checked
from .audit import audit_directory, check_docs_tree, explain_symbol, format_explain_text, load_parity_report, write_docs_tree
from .config import ManifestError, _parse_toml_fallback, validate_manifest_dict
from .contracts import CheckResult, FrameworkSpec, MissingArtifactError, Target
from .diff_coverage import DiffCoverageError, evaluate_diff_coverage
from .guards import run_all_guards
from .hardware import detect_hardware_fingerprint, qualify_full_executables, target_matches_runtime
from .paths import active_manifest, detect_standalone_framework, framework_config, framework_root, repo_root
from .receipts import _git_out, build_receipt, combine_verdicts, compute_source_identity, save_receipt, verify_receipt
from .remote import RemoteError, build_remote_plan, execute_remote, format_remote_plan
from .review import build_review_manifest, render_compact_card, render_review_html, render_review_text
from .status import collect_repo_status, render_status_text
from .typed_cuts import (
    TypedCutValidationError,
    diff_typed_cuts,
    emit_cuts_markdown,
    emit_verus_rust,
    generate_boundary_vectors,
    load_cut_spec,
)


def _resolve_target(name: str) -> Target:
    low = name.strip().lower()
    if low == "cpu":
        return Target(name="cpu", platform="cpu")
    if low.startswith("tpu"):
        return Target(name=low, platform="tpu")
    return Target(name=low, platform="gpu")


def _load_adapters_or_exit() -> Tuple[Dict[str, FrameworkSpec], Dict[str, str]]:
    return load_adapters_checked(repo_root())


def migrate_manifest_text(raw_text: str) -> Tuple[str, List[str]]:
    """Convert legacy `[frameworks.*]` / `ratchets` manifest syntax into canonical `[targets.*]` / `max_lines`."""
    changes: List[str] = []
    out_lines: List[str] = []
    for idx, line in enumerate(raw_text.splitlines(keepends=True), start=1):
        new_line = line
        m_fw = re.match(r"^(\s*)\[frameworks(\.[^\]]+)\](.*)$", new_line, flags=re.DOTALL)
        if m_fw:
            new_line = f"{m_fw.group(1)}[targets{m_fw.group(2)}]{m_fw.group(3)}"
            changes.append(f"L{idx}: [frameworks.*] -> [targets.*]")
        m_rat_hdr = re.match(r"^(\s*\[(?:targets|frameworks)\.[^\]]+)\.ratchets(\s*\].*)$", new_line, flags=re.DOTALL)
        if m_rat_hdr:
            new_line = f"{m_rat_hdr.group(1)}.max_lines{m_rat_hdr.group(2)}"
            changes.append(f"L{idx}: .ratchets] -> .max_lines]")
        m_rat_inline = re.match(r"^(\s*)ratchets(\s*=\s*\{.*)$", new_line, flags=re.DOTALL)
        if m_rat_inline:
            new_line = f"{m_rat_inline.group(1)}max_lines{m_rat_inline.group(2)}"
            changes.append(f"L{idx}: ratchets = {{...}} -> max_lines = {{...}}")
        out_lines.append(new_line)
    return "".join(out_lines), changes


def _validate_toml_text(toml_text: str, source: str) -> List[str]:
    try:
        import tomllib  # type: ignore[import-not-found]
        raw = tomllib.loads(toml_text)
    except ImportError:
        raw = _parse_toml_fallback(toml_text)
    return validate_manifest_dict(raw, source=source)


def qualify_framework(
    spec: FrameworkSpec,
    target: Target,
    *,
    tier: str = "pr",
    seeds: Sequence[int] = (101, 202),
    n_steps: int = 6,
    sign_key: Optional[Path] = None,
    profile_name: Optional[str] = None,
) -> Any:
    import numpy as np

    from .fuzz import run_fault_injection, run_trajectory_fuzz
    from .numerics import check_derivative_identities, multi_scale_taylor_check

    hw = detect_hardware_fingerprint()
    checks: List[CheckResult] = []
    exec_configs: List[Dict[str, Any]] = []
    limitations: List[str] = []

    if profile_name:
        from .profiles import ProfileHashMismatchError, ProfileMissingError, resolve_profile

        ok_hw, hw_msg = target_matches_runtime(target, hw)
        if not ok_hw:
            checks.append(CheckResult("target_hardware", "MISSING_EVIDENCE", hw_msg, {"hardware": hw}))
            limitations.append(f"Target hardware '{target.name}' not present on host ({hw_msg}).")
            return build_receipt(
                framework=spec.name, tier=tier, target=target.name, hardware=hw,
                execution_configs=exec_configs, checks=checks, limitations=limitations, sign_key=sign_key,
            )
        try:
            rprof = resolve_profile(spec.name, profile_name)
        except ProfileMissingError as exc:
            checks.append(CheckResult("profile_dataset", "MISSING_EVIDENCE", str(exc)))
            limitations.append(str(exc))
            return build_receipt(
                framework=spec.name, tier=tier, target=target.name, hardware=hw,
                execution_configs=exec_configs, checks=checks, limitations=limitations, sign_key=sign_key,
            )
        except ProfileHashMismatchError as exc:
            checks.append(CheckResult("profile_integrity", "FAIL", str(exc)))
            limitations.append(str(exc))
            return build_receipt(
                framework=spec.name, tier=tier, target=target.name, hardware=hw,
                execution_configs=exec_configs, checks=checks, limitations=limitations, sign_key=sign_key,
            )
        checks.append(
            CheckResult(
                "profile_integrity",
                "PASS",
                f"Resolved profile '{profile_name}' ({rprof.input_id}, sha256={rprof.input_sha256[:12]})",
                rprof.workload_payload(),
            )
        )
        qual_prof_fn = getattr(spec, "qualify_profile", None)
        if not callable(qual_prof_fn):
            msg = f"Adapter '{spec.name}' does not implement qualify_profile() for real-workload profile '{profile_name}' (refusing synthetic fallback)"
            checks.append(CheckResult("profile_execution", "MISSING_EVIDENCE", msg))
            limitations.append(msg)
        else:
            rng_p = np.random.default_rng(int(seeds[0]) + 313)
            checks.extend(qual_prof_fn(rprof, target, rng_p))
        return build_receipt(
            framework=spec.name, tier=tier, target=target.name, hardware=hw,
            execution_configs=exec_configs, checks=checks, limitations=limitations, sign_key=sign_key,
        )

    ok_hw, hw_msg = target_matches_runtime(target, hw)
    if not ok_hw:
        checks.append(CheckResult("target_hardware", "MISSING_EVIDENCE", hw_msg, {"hardware": hw}))
        limitations.append(f"Target hardware '{target.name}' not present on host ({hw_msg}).")
        return build_receipt(
            framework=spec.name,
            tier=tier,
            target=target.name,
            hardware=hw,
            execution_configs=exec_configs,
            checks=checks,
            limitations=limitations,
            sign_key=sign_key,
        )

    size = "large" if tier == "release" else "small"
    try:
        fuzz_res, observed_cfgs = run_trajectory_fuzz(spec, target, seeds=seeds, n_steps=n_steps, size=size)
    except MissingArtifactError as exc:
        checks.append(CheckResult("native_artifact", "MISSING_EVIDENCE", str(exc)))
        limitations.append(str(exc))
        return build_receipt(
            framework=spec.name,
            tier=tier,
            target=target.name,
            hardware=hw,
            execution_configs=exec_configs,
            checks=checks,
            limitations=limitations,
            sign_key=sign_key,
        )
    checks.append(fuzz_res)
    exec_configs.extend(observed_cfgs)

    fi_res = run_fault_injection(spec, target, seed=int(seeds[0]) + 500)
    checks.append(fi_res)

    # Smooth contracts: multi-scale median-slope Taylor + adjoint/Hessian symmetry + full-executable check
    # Qualify compiled executables across ALL configs in config_space(target) on the tier-appropriate case size.
    contract = spec.contract()
    rng = np.random.default_rng(int(seeds[0]) + 999)
    case = spec.gen_case(rng, size)
    cfgs = list(spec.config_space(target))
    if cfgs:
        per_cfg_exec_reports: Dict[str, Any] = {}
        exec_verdicts: List[CheckResult] = []
        for idx_c, cfg in enumerate(cfgs):
            prod = spec.build(cfg, case)
            try:
                ex_res = qualify_full_executables(prod, contract, target)
                cfg_label = ",".join(f"{k}={v}" for k, v in sorted(cfg.items()))
                per_cfg_exec_reports[cfg_label] = {
                    "verdict": ex_res.verdict,
                    "detail": ex_res.detail,
                    "executables": ex_res.metrics.get("executables", {}),
                }
                exec_verdicts.append(ex_res)
                if idx_c == 0 and contract.kind == "smooth":
                    traj = [q for q in spec.gen_trajectory(rng, case, 4) if isinstance(q, dict) and "p" in q]
                    if len(traj) >= 2:
                        p0 = np.asarray(traj[1]["p"], dtype=np.float64)
                        v1 = np.asarray(traj[1]["v"], dtype=np.float64)
                        v2 = rng.normal(0.0, 0.05, size=v1.shape)
                        v2[0] = -0.0012
                        val_fn = lambda q: prod.observe({"p": q, "v": v1}).outputs["values"]
                        jac_fn = lambda q: prod.observe({"p": q, "v": v1}).outputs["jacobian"]
                        hvp_fn = lambda q, tv: prod.observe({"p": q, "v": tv}).outputs["hvp"]
                        f0 = np.asarray(val_fn(p0), dtype=np.float64)
                        w_proj = np.linspace(0.7, 1.3, f0.size, dtype=np.float64) if f0.size > 0 else np.ones(1)
                        checks.append(
                            multi_scale_taylor_check(
                                val_fn,
                                jac_fn,
                                hvp_fn,
                                p0,
                                v1,
                                weights=w_proj,
                                require_nonzero_curvature=contract.require_nonzero_curvature,
                            )
                        )
                        checks.append(
                            check_derivative_identities(
                                jac_fn,
                                hvp_fn,
                                p0,
                                v1,
                                v2,
                                w_proj,
                                rtol=contract.grad_rtol,
                                atol=contract.atol,
                            )
                        )
            finally:
                prod.close()
        agg_verdict = combine_verdicts(exec_verdicts)
        bad_details = [f"{k}: {v['detail']}" for k, v in per_cfg_exec_reports.items() if v["verdict"] != "PASS"]
        agg_detail = (
            f"Qualified executables across all {len(cfgs)} config(s) on {target.name} ({size})"
            if not bad_details
            else "; ".join(bad_details)
        )
        checks.append(
            CheckResult(
                "hardware_executables",
                agg_verdict,
                agg_detail,
                {"configs": per_cfg_exec_reports, "hardware": hw},
            )
        )

    # Optional framework-specific extra checks (e.g. counting/stochastic/artifact invariants)
    extra_fn = getattr(spec, "extra_checks", None)
    if callable(extra_fn):
        checks.extend(extra_fn(target, rng))

    # Compute any declared manifest backends not exercised by this qualification target
    from .guards import resolve_backend_guard_plan

    _bplan = resolve_backend_guard_plan(framework=spec.name)
    _decl_backends = _bplan["backends_by_fw"].get(spec.name, [])
    _unverified: List[str] = []
    for _b in _decl_backends:
        if _b == "cuda-ptx" and target.name == "cpu":
            _unverified.append(f"{spec.name}:{_b}")

    return build_receipt(
        framework=spec.name,
        tier=tier,
        target=target.name,
        hardware=hw,
        execution_configs=exec_configs,
        checks=checks,
        limitations=limitations,
        sign_key=sign_key,
        unverified_backends=_unverified,
    )


def main(argv: Optional[Sequence[str]] = None, *, prog: str = "verikon") -> int:
    # Plain-English 5-verb aliases: `thresholds` -> `cuts`,
    # `ref record|check|explore` -> `oracle capture` / `oracle replay` / `mine`.
    # (`hash` is a dedicated subcommand matching native `verikon hash <file>`, distinct from
    # `verify <receipt.json>` which verifies canonical receipt digests.)
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv:
        if raw_argv[0] == "ir-check":
            try:
                from . import ir_check as _ir_check  # type: ignore[attr-defined]
            except ImportError as exc:
                if any(f in ("-h", "--help") for f in raw_argv[1:]):
                    print(f"usage: {prog} ir-check [options]")
                    print("Verify Verikon IR backend parity & FP64/AD contracts (requires verikon.ir_check + numpy).")
                    return 0
                print(
                    f"ERROR: `{prog} ir-check` unavailable ({exc}).",
                    file=sys.stderr,
                )
                return 2
            ir_main = getattr(_ir_check, "main", None)
            if not callable(ir_main):
                print("ERROR: `verikon.ir_check` does not expose a callable `main(argv)` entry point.", file=sys.stderr)
                return 2
            return int(ir_main(raw_argv[1:]))
        if raw_argv[0] == "thresholds":
            raw_argv[0] = "cuts"
        elif raw_argv[0] == "ref" and len(raw_argv) >= 2:
            if raw_argv[1] == "record":
                raw_argv = ["oracle", "capture", *raw_argv[2:]]
            elif raw_argv[1] == "check":
                raw_argv = ["oracle", "replay", *raw_argv[2:]]
            elif raw_argv[1] == "explore":
                raw_argv = ["mine", *raw_argv[2:]]
    argv = raw_argv

    epilog = (
        f"Core 5-verb workflow ({prog}):\n"
        f"  1. {prog} init <name>        Start a verified project\n"
        f"  2. {prog} check [target]     Run proofs, GPU/ABI/numeric checks, line limits & docs\n"
        f"  3. {prog} review --base ...  Classify PR (equivalent / behavior-changed / blocked) + PR card\n"
        f"  4. {prog} ref record|check|explore  Record, replay, or coverage-explore legacy outputs\n"
        f"  5. {prog} hash <file>        Verify SHA-256 checksums / receipts\n"
    )
    ap = argparse.ArgumentParser(
        prog=prog,
        description=f"Verikon — formal verification, compiler checks, and behavior-aware PR review (`{prog}`).",
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run qualification suite for one framework or 'all'")
    p_run.add_argument("framework", help="Framework name or 'all'")
    p_run.add_argument("--tier", choices=["pr", "nightly", "release"], default="pr")
    p_run.add_argument("--target", default="cpu", help="Named target hardware: cpu, gpu, cuda, rocm, metal, tpu, v100, h200")
    p_run.add_argument("--profile", default=None, help="Optional declarative real-workload profile name from hepqual.toml")
    p_run.add_argument("--remote", default=None, help="Optional user-local remote name from ~/.config/hepqual/local.toml")
    p_run.add_argument("--allow-dirty-advisory", action="store_true", help="Allow remote execution on dirty worktree (marked advisory)")
    p_run.add_argument("--local-config", type=Path, default=None, help="Explicit local config TOML for remotes/datasets")
    p_run.add_argument("--seeds", type=int, default=2)
    p_run.add_argument("--steps", type=int, default=6)
    p_run.add_argument("--receipt", type=Path, default=None)
    p_run.add_argument("--sign-key", type=Path, default=None)
    p_run.add_argument("--json", action="store_true")

    p_doc = sub.add_parser("doctor", help="Read-only preflight check of manifest, adapters, tools, freshness, hardware, and profiles")
    p_doc.add_argument("framework", nargs="?", default="all", help="Framework name or 'all'")
    p_doc.add_argument("--target", default="cpu", help="Named target hardware to check")
    p_doc.add_argument("--json", action="store_true")

    p_init = sub.add_parser("init", help="Scaffold a turnkey UNQUALIFIED verification setup for a new repository")
    p_init.add_argument("name", help="Framework/project name")
    p_init.add_argument("--path", type=Path, default=Path("."), help="Target repository directory")
    p_init.add_argument("--kind", choices=["jax", "rust", "hybrid"], default="jax")
    p_init.add_argument("--domain", default=None, help="Domain plugin id (e.g. generic, hep, genetics, pde)")
    p_init.add_argument("--domain-plugin", default="", help="Custom domain plugin reference 'module.path:Object'")
    p_init.add_argument("--force", action="store_true", help="Overwrite existing scaffold files")
    p_init.add_argument("--json", action="store_true")

    p_orc = sub.add_parser("oracle", help="Capture or replay frozen legacy reference oracles")
    orc_sub = p_orc.add_subparsers(dest="oracle_cmd", required=True)
    p_ocap = orc_sub.add_parser("capture", help="Run a legacy executable across thread counts and freeze .npz + .json oracle")
    p_ocap.add_argument("--cmd", dest="legacy_cmd", required=True, help="Legacy command template supporting {out_npz}, {threads}, {input}")
    p_ocap.add_argument("--out", type=Path, required=True, help="Output directory for frozen oracle files")
    p_ocap.add_argument("--name", default="oracle", help="Oracle bundle base name")
    p_ocap.add_argument("--input", type=Path, default=None, help="Optional input file to hash and pass as {input}")
    p_ocap.add_argument("--threads", default="1", help="Comma-separated thread counts (e.g. 1,4) to measure repeatability spread")
    p_ocap.add_argument("--cwd", type=Path, default=None)
    p_ocap.add_argument("--json", action="store_true")

    p_orep = orc_sub.add_parser("replay", help="Compare candidate .npz/.json output against a frozen oracle")
    p_orep.add_argument("oracle_json", type=Path, help="Frozen oracle .json metadata file")
    p_orep.add_argument("candidate", type=Path, help="Candidate .npz or .json output file")
    p_orep.add_argument("--rtol", type=float, default=1e-10)
    p_orep.add_argument("--atol", type=float, default=1e-12)
    p_orep.add_argument("--json", action="store_true")

    p_mine = sub.add_parser("mine", help="Coverage-guided legacy oracle mining and divergence witness discovery")
    p_mine.add_argument("--spec", type=Path, required=True, help="JSON file listing input ParamSpecs (`params: [...]`)")
    p_mine.add_argument("--legacy-cmd", required=True, help="Legacy command template (supports `{input_json}` and `{param}`)")
    p_mine.add_argument("--candidate-cmd", default=None, help="Optional verified candidate command template for differential mining")
    p_mine.add_argument("--coverage-bin", type=Path, default=None, help="Optional LLVM-instrumented native legacy binary for branch coverage")
    p_mine.add_argument("--source-filter", default=None, help="Optional filename substring filter for LLVM coverage")
    p_mine.add_argument("--out", type=Path, required=True, help="Output directory for frozen mined oracle + witnesses")
    p_mine.add_argument("--name", default="mined_oracle", help="Output bundle basename")
    p_mine.add_argument("--budget", type=int, default=120, help="Coverage-guided mutation budget")
    p_mine.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    p_mine.add_argument("--rtol", type=float, default=1e-10)
    p_mine.add_argument("--atol", type=float, default=1e-12)
    p_mine.add_argument("--cwd", type=Path, default=None)
    p_mine.add_argument("--json", action="store_true")

    p_plan = sub.add_parser("plan", help="Print the exact dry-run remote execution plan without running SSH")
    p_plan.add_argument("--remote", required=True, help="Remote name from ~/.config/hepqual/local.toml")
    p_plan.add_argument("--allow-dirty-advisory", action="store_true")
    p_plan.add_argument("--local-config", type=Path, default=None)
    p_plan.add_argument("--json", action="store_true")
    p_plan.add_argument("remote_args", nargs=argparse.REMAINDER, help="hepqual subcommand and flags to run remotely")

    p_guard = sub.add_parser("guard", help="Run boundary guards (auto-selected from declared backends via --auto, or explicit flags)")
    p_guard.add_argument("--framework", default="all", help="Framework scope or 'all'")
    p_guard.add_argument("--auto", action="store_true", help="Auto-select all guards matching `backends` / `ptx_paths` in verikon.toml")
    p_guard.add_argument("--strict", action="store_true", help="Fail closed if any declared backend remains unverified")
    p_guard.add_argument("--ad-fuzz", action="store_true", help="Also probe all emitted JAX kernels & AD-singularity corners")
    p_guard.add_argument("--fp-bounds", action="store_true", help="Also run outward-rounded Interval-Taylor FP64 rounding & quantization sensitivity guards")
    p_guard.add_argument("--hlo", action="store_true", help="Also run static XLA HLO precision, mixed-dtype dot, and compiled VRAM temp-buffer audit")
    p_guard.add_argument("--ffi-gen", action="store_true", help="Also run single-spec verus_ffi_gen Rust/C++17/Python/nm byte-verification guard")
    p_guard.add_argument("--ptx", type=Path, nargs="+", default=None, help="Audit one or more compiled NVIDIA .ptx files or directories for FP64 precision, fast-math, spills, and barrier safety")
    p_guard.add_argument("--format", choices=["text", "json", "sarif"], default="text", help="Output format (default: text)")
    p_guard.add_argument("--json", action="store_true", help="Alias for --format json")

    p_ver = sub.add_parser("verify", help="Verify canonical sha256 digest of a saved receipt")
    p_ver.add_argument("receipt_path", type=Path)

    p_hash = sub.add_parser("hash", help="Compute or verify SHA-256 checksum of a file")
    p_hash.add_argument("file_path", type=Path)
    p_hash.add_argument("--sha256", dest="expected_sha256", default=None, help="Optional expected 64-hex SHA-256 digest")
    p_hash.add_argument("--json", action="store_true")

    p_bench = sub.add_parser("bench", help="Run Lane 1 (structural) or Lane 2 (measured) performance profiling")
    p_bench.add_argument("framework", help="Framework name or 'all'")
    p_bench.add_argument("--mode", choices=["structural", "measured"], default="structural")
    p_bench.add_argument("--tier", choices=["pr", "nightly", "release"], default="pr")
    p_bench.add_argument("--target", default="cpu", help="Named target hardware: cpu, gpu, cuda, rocm, metal, tpu, v100, h200")
    p_bench.add_argument("--profile", default=None, help="Optional declarative real-workload profile from hepqual.toml")
    p_bench.add_argument("--remote", default=None, help="Optional user-local remote name from ~/.config/hepqual/local.toml")
    p_bench.add_argument("--allow-dirty-advisory", action="store_true")
    p_bench.add_argument("--local-config", type=Path, default=None)
    p_bench.add_argument("--pairs", type=int, default=5)
    p_bench.add_argument("--threads", default="1", help="Comma-separated thread counts for Lane 2 (e.g. 1 or 1,4)")
    p_bench.add_argument("--allow-local", action="store_true", help="Permit Lane 2 measurement on non-dedicated workstation")
    p_bench.add_argument("--policy", type=Path, default=None)
    p_bench.add_argument("--qual-receipt", type=Path, default=None, help="Existing passing qualification receipt to bind")
    p_bench.add_argument("--receipt", type=Path, default=None, help="Output path for PerformanceProfile JSON")
    p_bench.add_argument("--json", action="store_true")

    p_cmp = sub.add_parser("compare", help="Compare baseline and candidate PerformanceProfiles under the One-Factor Rule")
    p_cmp.add_argument("baseline", type=Path)
    p_cmp.add_argument("candidate", type=Path)
    p_cmp.add_argument("--policy", type=Path, default=None)
    p_cmp.add_argument("--qual-base", type=Path, default=None, help="Optional qualification receipt to cryptographically verify baseline")
    p_cmp.add_argument("--qual-cand", type=Path, default=None, help="Optional qualification receipt to cryptographically verify candidate")
    p_cmp.add_argument("--json", action="store_true")

    p_del = sub.add_parser("delta", help="Compute pinned base-vs-head numerical shift for physicist PR review")
    p_del.add_argument("framework", help="Framework name or 'all'")
    p_del.add_argument("--base", default="HEAD~1", help="Base git revision")
    p_del.add_argument("--head", default="WORKTREE", help="Head git revision or WORKTREE")
    p_del.add_argument("--target", default="cpu")
    p_del.add_argument("--seed", type=int, default=101)
    p_del.add_argument("--steps", type=int, default=4)
    p_del.add_argument("--size", choices=["small", "large"], default="small")
    p_del.add_argument("--snapshot-out", type=Path, default=None, help="Write only a scenario snapshot JSON")
    p_del.add_argument("--base-snap", type=Path, default=None, help="Compare two precomputed snapshot JSONs")
    p_del.add_argument("--head-snap", type=Path, default=None, help="Compare two precomputed snapshot JSONs")
    p_del.add_argument("--receipt", type=Path, default=None, help="Output path for delta receipt JSON")
    p_del.add_argument("--json", action="store_true")

    p_rev = sub.add_parser("review", help="Aggregate verus-audit & verikon receipts into a PR Review Card (Markdown, HTML, JSON, or text)")
    p_rev.add_argument("--base", required=True, help="Base git revision")
    p_rev.add_argument("--head", default="WORKTREE", help="Head git revision or WORKTREE")
    p_rev.add_argument("--repo", type=Path, default=None)
    p_rev.add_argument("--evidence-dir", type=Path, default=None)
    p_rev.add_argument("--require-evidence", action="store_true", help="Fail closed if any touched framework is missing CI receipts")
    p_rev.add_argument("--narrate", action="store_true")
    p_rev.add_argument("--summary-file", type=Path, default=None)
    p_rev.add_argument("--pr-url", default=None, help="Optional GitHub PR URL for direct #diff-<sha256> jump links")
    p_rev.add_argument("--report-url", default=None, help="Optional URL to uploaded interactive HTML review report")
    p_rev.add_argument("--format", choices=["markdown", "html", "json", "text"], default="markdown", help="Output format (default: markdown)")
    p_rev.add_argument("--markdown", action="store_true", help="Alias for --format markdown")
    p_rev.add_argument("--html", action="store_true", help="Alias for --format html")
    p_rev.add_argument("--json", action="store_true", help="Alias for --format json")
    p_rev.add_argument("--out", type=Path, default=None, help="Write output in the selected format to PATH")
    p_rev.add_argument("--json-out", type=Path, default=None)
    p_rev.add_argument("--markdown-out", type=Path, default=None)
    p_rev.add_argument("--html-out", type=Path, default=None)

    p_st = sub.add_parser("status", help="One-screen human inspection of current repository proofs, budgets, and docs")
    p_st.add_argument("--framework", default="all", help="Framework name or 'all'")
    p_st.add_argument("--json", action="store_true")

    p_chk = sub.add_parser("check", help="Run the unified PR gate loop (build/guard/run/bench/delta/docs/review) in one command")
    p_chk.add_argument("framework", nargs="?", default="auto", help="Framework/target name, 'all', or 'auto' (touched frameworks)")
    p_chk.add_argument("--framework", dest="framework_opt", default=None, help="Explicit framework/target selector (alias for positional framework)")
    p_chk.add_argument("--base", default="HEAD", help="Base git revision (e.g. main or HEAD~1)")
    p_chk.add_argument("--head", default="WORKTREE", help="Head git revision or WORKTREE")
    p_chk.add_argument("--target", default="cpu", help="Named target hardware: cpu, gpu, cuda, rocm, metal, tpu, v100, h200")
    p_chk.add_argument("--profile", default=None, help="Optional real-workload profile name from hepqual.toml")
    p_chk.add_argument("--tier", choices=["pr", "nightly", "release"], default="pr")
    p_chk.add_argument("--seeds", type=int, default=2)
    p_chk.add_argument("--steps", type=int, default=6)
    p_chk.add_argument("--out-dir", type=Path, default=None, help="Directory to keep generated receipts")
    p_chk.add_argument("--build", action="store_true", help="Force framework build_cmd from hepqual.toml (alias for --build-mode force)")
    p_chk.add_argument("--no-build", action="store_true", help="Never run build_cmd even if stale (alias for --build-mode never)")
    p_chk.add_argument("--build-mode", choices=["auto", "force", "never"], default=None, help="Content-addressed freshness policy (default: auto)")
    p_chk.add_argument("--skip-delta", action="store_true", help="Skip base-vs-head numerical delta check")
    p_chk.add_argument("--skip-docs", action="store_true", help="Skip verification docs drift check")
    p_chk.add_argument("--no-ad-fuzz", action="store_true", help="Skip 200-kernel AD-NaN corner fuzzer")
    p_chk.add_argument("--require-evidence", action="store_true", help="Fail closed if any required CI receipt is missing")
    p_chk.add_argument("--format", choices=["text", "json", "markdown"], default="text", help="Output format")
    p_chk.add_argument("--json", action="store_true", help="Alias for --format json (emits hepqual.check.v2 repair JSON)")

    p_exp = sub.add_parser("explain", help="Terminal lookup for any physics formula, model, or verified Rust symbol")
    p_exp.add_argument("query", type=str, help="Substring of kernel name, model name, or Rust symbol (e.g. tanh2)")
    p_exp.add_argument("--framework", default="all", help="Optional framework scope (default: auto/all)")
    p_exp.add_argument("--edit-guide", action="store_true", help="Show exact Verus/generated line spans and regenerate/verify commands")
    p_exp.add_argument("--json", action="store_true")

    p_docs = sub.add_parser("docs", help="Check or regenerate zero-drift task-first verification docs")
    p_docs.add_argument("framework", nargs="?", default="all", help="Framework name or 'all'")
    p_docs.add_argument("--check", action="store_true", help="Verify docs match live source byte-for-byte")
    p_docs.add_argument("--write", action="store_true", help="Regenerate docs in place from hepqual.toml")

    p_cuts = sub.add_parser("cuts", help="Validate, render, check, compile, or diff narrow typed selection cut specs")
    p_cuts.add_argument("--spec", type=Path, default=None, help="Path to verikon.typed_cuts.v1 JSON spec (defaults to pilot wremnants_muon_cuts.json)")
    p_cuts.add_argument("--check", action="store_true", help="Check Markdown cut table matches spec byte-for-byte")
    p_cuts.add_argument("--write", action="store_true", help="Write Markdown cut table to default or --write-md path")
    p_cuts.add_argument("--check-md", type=Path, default=None, help="Verify the specified Markdown file matches --spec byte-for-byte")
    p_cuts.add_argument("--write-md", type=Path, default=None, help="Write rendered Markdown cut table to the specified path")
    p_cuts.add_argument("--emit-rust", type=Path, default=None, help="Compile deterministic Verus Rust module to the specified path")
    p_cuts.add_argument("--diff", nargs=2, metavar=("BASE_JSON", "HEAD_JSON"), type=Path, default=None, help="Diff two typed-cut JSON specs and emit boundary witnesses")
    p_cuts.add_argument("--vectors", action="store_true", help="Print mechanical IEEE-754 boundary probe vectors as JSON")
    p_cuts.add_argument("--json", action="store_true", help="Emit structured JSON output")

    p_plug = sub.add_parser("plugins", help="List available Verikon domain plugins and show active repo domain")
    p_plug.add_argument("--json", action="store_true", help="Emit structured JSON output")

    p_mig = sub.add_parser(
        "migrate",
        help="Migrate legacy `[frameworks.*]`/`ratchets`/`hepqual.toml` manifests to canonical `[targets.*]`/`max_lines`/`verikon.toml`",
    )
    p_mig.add_argument("--path", type=Path, default=None, help="Repository directory (defaults to auto-detected repo root)")
    p_mig.add_argument("--write", action="store_true", help="Write canonical `verikon.toml` in place (dry-run by default)")
    p_mig.add_argument("--json", action="store_true", help="Emit structured JSON migration report")

    p_ir = sub.add_parser(
        "ir-check",
        help="Verify Verikon IR files against domain and FP64/AD contracts (lazy-loads verikon.ir_check)",
    )
    p_ir.add_argument("ir_args", nargs=argparse.REMAINDER, help="Arguments forwarded to verikon.ir_check")

    p_dc = sub.add_parser(
        "diff-coverage",
        help="Intersect git-changed executable lines/branches against parity coverage artifacts",
    )
    p_dc.add_argument("--base", required=True, help="Base git revision")
    p_dc.add_argument("--head", default="WORKTREE", help="Head git revision or WORKTREE")
    p_dc.add_argument("--repo", type=Path, default=None, help="Repository root (defaults to auto-detected repo root)")
    p_dc.add_argument(
        "--coverage",
        action="append",
        required=True,
        type=Path,
        help="Coverage artifact (.json for llvm-cov or coverage.py, or .info/.lcov). Repeatable.",
    )
    p_dc.add_argument("--framework", default="all", help="Framework label for receipt (default: all)")
    p_dc.add_argument("--out", type=Path, default=None, help="Optional output path for diff_coverage receipt JSON")
    p_dc.add_argument("--json", action="store_true", help="Emit structured JSON output")

    args = ap.parse_args(argv)

    if args.cmd == "diff-coverage":
        repo = (args.repo or repo_root()).resolve()
        try:
            rep = evaluate_diff_coverage(
                repo,
                args.base,
                args.head,
                args.coverage,
                framework=args.framework,
            )
        except (DiffCoverageError, OSError, ValueError) as exc:
            print(f"ERROR: {prog} diff-coverage failed: {exc}", file=sys.stderr)
            return 2
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            print(f"=== {prog} diff-coverage [{rep['framework']}]: {rep['verdict']} ===")
            print(
                f"  Changed executable lines: {rep['covered_lines']}/{rep['changed_executable_lines']}; "
                f"changed branches: {rep['covered_branches']}/{rep['changed_branches']}"
            )
            if rep["missing_files"]:
                print(f"  Missing files from coverage: {', '.join(rep['missing_files'])}")
            for ul in rep["uncovered_lines"][:10]:
                src = f" — {ul['source']}" if ul.get("source") else ""
                print(f"  [UNCOVERED LINE] {ul['file']}:{ul['line']}{src}")
            if len(rep["uncovered_lines"]) > 10:
                print(f"  ... (+{len(rep['uncovered_lines']) - 10} more uncovered lines)")
            for ub in rep["uncovered_branches"][:10]:
                src = f" — {ub['source']}" if ub.get("source") else ""
                print(f"  [UNCOVERED BRANCH] {ub['file']}:{ub['line']} ({ub['branch']}){src}")
            if len(rep["uncovered_branches"]) > 10:
                print(f"  ... (+{len(rep['uncovered_branches']) - 10} more uncovered branches)")
        return 0 if rep["verdict"] == "PASS" else 1

    if args.cmd == "plugins":
        from verikon.plugins import discover_domain_plugins, resolve_repo_plugin
        all_plugins = discover_domain_plugins()
        active_plugin, brand = resolve_repo_plugin(repo_root())
        payload = {
            "active_domain": active_plugin.domain_id,
            "active_plugin": active_plugin.to_dict(),
            "brand": brand,
            "available_plugins": {k: v.to_dict() for k, v in sorted(all_plugins.items())},
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"=== {prog} plugins (active: {active_plugin.domain_id} [{active_plugin.display_name}], brand={brand}) ===")
            for k, p in sorted(all_plugins.items()):
                mark = "*" if k == active_plugin.domain_id else " "
                print(f"  {mark} {k:<12} [{p.source}] {p.display_name} — {p.description}")
        return 0

    if args.cmd == "migrate":
        root = (args.path or repo_root()).resolve()
        src_path = root / "verikon.toml"
        if not src_path.is_file():
            src_path = root / "hepqual.toml"
        if not src_path.is_file():
            print(f"ERROR: no verikon.toml or hepqual.toml found in {root}", file=sys.stderr)
            return 2
        dst_path = root / "verikon.toml"
        raw_text = src_path.read_text(encoding="utf-8")
        migrated_text, changes = migrate_manifest_text(raw_text)
        val_errs = _validate_toml_text(migrated_text, source=str(dst_path.name))
        if val_errs:
            print(f"ERROR: migrated manifest failed validation: {'; '.join(val_errs)}", file=sys.stderr)
            return 2
        changed = (migrated_text != raw_text) or (src_path.name != dst_path.name)
        written = False
        if args.write and changed:
            dst_path.write_text(migrated_text, encoding="utf-8")
            written = True
        diff_txt = "".join(
            difflib.unified_diff(
                raw_text.splitlines(keepends=True),
                migrated_text.splitlines(keepends=True),
                fromfile=src_path.name,
                tofile=dst_path.name,
            )
        )
        payload = {
            "schema": 1,
            "source": str(src_path),
            "target": str(dst_path),
            "changed": changed,
            "written": written,
            "changes": changes,
            "diff": diff_txt,
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            action = "WROTE" if written else ("DRY-RUN" if changed else "UP-TO-DATE")
            print(f"=== {prog} migrate: {action} ({src_path.name} -> {dst_path.name}, {len(changes)} edit(s)) ===")
            if diff_txt:
                print(diff_txt, end="")
            elif not changed:
                print("  Manifest already uses canonical [targets.*] / max_lines syntax.")
            if changed and not written:
                print("  Re-run with `--write` to apply.")
        return 0

    if args.cmd == "doctor":
        from .doctor import render_doctor_text, run_doctor

        rep = run_doctor(framework=args.framework, target=_resolve_target(args.target))
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            print(render_doctor_text(rep))
        v = rep["verdict"]
        if v == "PASS":
            return 0
        if v == "ERROR":
            return 2
        if v in ("MISSING_EVIDENCE", "INCONCLUSIVE"):
            return 3
        return 1

    if args.cmd == "init":
        from .scaffold import init_repo

        eff_domain = args.domain if args.domain is not None else ("generic" if prog == "verikon" and not args.domain_plugin else None)
        rep = init_repo(
            args.name,
            path=args.path,
            kind=args.kind,
            domain=eff_domain,
            domain_plugin=str(args.domain_plugin or ""),
            force=bool(args.force),
        )
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            print(f"=== {prog} init: {rep['framework']} ({rep['status']}) ===")
            print(f"  Root:    {rep['root']}")
            print(f"  Written: {', '.join(rep['written']) or '(none)'}")
            if rep["skipped"]:
                print(f"  Skipped: {', '.join(rep['skipped'])} (use --force to overwrite)")
            print("  Next:    see qualification/README.md to capture a legacy oracle and wire qualification/adapter.py")
        return 0

    if args.cmd == "oracle":
        from .scaffold import capture_oracle, replay_oracle

        if args.oracle_cmd == "capture":
            tlist = [int(x.strip()) for x in str(args.threads).split(",") if x.strip()] or [1]
            try:
                rep = capture_oracle(
                    args.legacy_cmd,
                    out_dir=args.out,
                    name=args.name,
                    input_path=args.input,
                    threads=tlist,
                    cwd=args.cwd,
                )
            except Exception as exc:
                print(f"ERROR: oracle capture failed: {exc}", file=sys.stderr)
                return 2
            if args.json:
                print(json.dumps(rep, indent=2))
            else:
                sp = rep["metadata"]["repeatability_spread"]
                print(f"=== {prog} oracle capture: {args.name} ===")
                print(f"  Metadata: {rep['metadata_path']}")
                print(f"  Arrays:   {rep['npz_path']} (sha256={rep['metadata']['output_sha256'][:16]}...)")
                print(f"  Threads:  {rep['metadata']['threads_tested']} (repeatability spread: max_abs={sp['max_abs']:.2e}, max_rel={sp['max_rel']:.2e})")
            return 0
        rep = replay_oracle(args.oracle_json, args.candidate, rtol=float(args.rtol), atol=float(args.atol))
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            print(f"=== {prog} oracle replay: {rep['verdict']} ===")
            print(f"  {rep['detail']}")
        if rep["verdict"] == "PASS":
            return 0
        return 2 if rep["verdict"] == "ERROR" else 1

    if args.cmd == "mine":
        from .mine import MineError, ParamSpec, make_command_runner, mine_legacy_oracle

        try:
            raw_spec = json.loads(args.spec.read_text(encoding="utf-8"))
            p_list = raw_spec.get("params", raw_spec) if isinstance(raw_spec, dict) else raw_spec
            params = [ParamSpec.from_dict(p) for p in p_list]
            leg_run = make_command_runner(
                args.legacy_cmd,
                cwd=args.cwd,
                coverage_binary=args.coverage_bin,
                source_filter=args.source_filter,
            )
            cand_run = (
                make_command_runner(args.candidate_cmd, cwd=args.cwd)
                if args.candidate_cmd
                else None
            )
            rep = mine_legacy_oracle(
                params,
                leg_run,
                candidate_runner=cand_run,
                budget=int(args.budget),
                seed=int(args.seed),
                rtol=float(args.rtol),
                atol=float(args.atol),
                out_dir=args.out,
                name=args.name,
            )
            m_rev, _, _, m_dirty = compute_source_identity(repo_root(), None)
            rep.setdefault("git_revision", m_rev)
            rep.setdefault("worktree_dirty", m_dirty)
            if rep.get("oracle_json"):
                oj = Path(rep["oracle_json"])
                if oj.is_file():
                    oj.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        except (MineError, OSError, ValueError) as exc:
            print(f"ERROR: {prog} mine failed: {exc}", file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            cov = rep["coverage"]
            print(f"=== {prog} mine: {rep['name']} ===")
            print(
                f"  Evaluated: {rep['total_evaluations']} -> minimized corpus: {rep['minimized_corpus_size']} cases"
            )
            print(
                f"  Legacy coverage: {cov['unique_lines']} lines, {cov['unique_branches']}/{cov['total_branches']} branches"
                + (f" ({cov['branch_coverage_pct']}%)" if cov["branch_coverage_pct"] is not None else "")
            )
            print(f"  Classifications: {rep['classifications']} (witnesses={rep['witness_count']})")
        return 0

    if args.cmd == "plan":
        r_args = list(args.remote_args)
        if r_args and r_args[0] == "--":
            r_args = r_args[1:]
        if not r_args:
            print("ERROR: `hepqual plan --remote <name> -- <hepqual subcommand ...>` requires remote arguments.", file=sys.stderr)
            return 2
        try:
            plan = build_remote_plan(
                args.remote,
                r_args,
                local_config_file=args.local_config,
                allow_dirty_advisory=bool(args.allow_dirty_advisory),
            )
        except (RemoteError, ManifestError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(plan.to_dict(), indent=2))
        else:
            print(format_remote_plan(plan))
        return 0

    if args.cmd == "guard":
        from . import __version__ as _vk_version
        from .guards import (
            audited_ffi_specs_from_results,
            audited_hlo_fws_from_results,
            audited_ptx_paths_from_results,
            build_guard_json_report,
            compute_unverified_backends,
            render_guard_sarif,
            resolve_guard_verdict,
        )

        res = run_all_guards(
            framework=args.framework,
            include_ad_fuzz=bool(args.ad_fuzz),
            run_fp_bounds=bool(args.fp_bounds),
            run_hlo=bool(args.hlo),
            run_ffi_gen=bool(args.ffi_gen),
            ptx_paths=args.ptx,
            auto_backends=bool(args.auto),
        )
        verdict = combine_verdicts(res)
        r_root = repo_root()
        audited_ptx = audited_ptx_paths_from_results(res)
        audited_ffi = audited_ffi_specs_from_results(res)
        audited_hlo = audited_hlo_fws_from_results(res)
        audited_lean = {
            r.name.split(":", 1)[1]
            for r in res
            if r.verdict == "PASS" and r.name.startswith("lean4_guard:")
        }
        unverified = compute_unverified_backends(
            framework=args.framework,
            run_hlo=bool(audited_hlo),
            run_ffi_gen=bool(audited_ffi),
            run_ptx=bool(audited_ptx),
            run_lean=bool(audited_lean),
            auto_backends=False,
            audited_ptx_paths=audited_ptx,
            audited_ffi_specs=audited_ffi,
            audited_lean_fws=audited_lean,
            audited_hlo_fws=audited_hlo,
            root=r_root,
        )
        strict_mode = (
            bool(args.auto)
            or bool(args.strict)
            or (bool(args.ptx) and any(str(u).endswith(":cuda-ptx") for u in unverified))
        )
        eff_verdict, guard_pass = resolve_guard_verdict(verdict, unverified, strict=strict_mode)
        out_fmt = "json" if args.json else args.format
        if out_fmt == "json":
            fw_path = None if args.framework == "all" else framework_root(args.framework, root=r_root)
            g_rev, _, _, g_dirty = compute_source_identity(r_root, fw_path)
            payload = build_guard_json_report(
                framework=args.framework,
                checks=res,
                unverified_backends=unverified,
                base_verdict=verdict,
                git_revision=g_rev,
                worktree_dirty=g_dirty,
                strict=strict_mode,
            )
            print(json.dumps(payload, indent=2))
        elif out_fmt == "sarif":
            sarif_doc = render_guard_sarif(
                res,
                unverified_backends=unverified,
                strict=strict_mode,
                version=_vk_version,
            )
            print(json.dumps(sarif_doc, indent=2))
        else:
            print(f"=== {prog} guard: {eff_verdict} ===")
            for c in res:
                print(f"  [{c.verdict}] {c.name}: {c.detail}")
            if unverified:
                lvl = "FAIL" if strict_mode else "INFO"
                print(f"  [{lvl}] unverified_backends: {', '.join(unverified)}")
        return 0 if guard_pass else 1

    if args.cmd == "check":
        from .check import run_unified_check
        if args.framework_opt is not None:
            if args.framework != "auto" and args.framework != args.framework_opt:
                print(
                    f"ERROR: conflicting framework selectors: positional '{args.framework}' vs --framework '{args.framework_opt}'",
                    file=sys.stderr,
                )
                return 2
            selected_fw = args.framework_opt
        else:
            selected_fw = args.framework

        # Reject contradictory build-mode flags explicitly (fail closed)
        if args.build and args.no_build:
            print("ERROR: conflicting flags --build and --no-build", file=sys.stderr)
            return 2
        if args.build_mode is not None:
            if args.build and args.build_mode != "force":
                print(f"ERROR: conflicting flags --build and --build-mode {args.build_mode}", file=sys.stderr)
                return 2
            if args.no_build and args.build_mode != "never":
                print(f"ERROR: conflicting flags --no-build and --build-mode {args.build_mode}", file=sys.stderr)
                return 2

        # Guard against confusing --target (hardware) with --framework (manifest project/target)
        _KNOWN_HW_TARGETS = frozenset({"cpu", "gpu", "cuda", "rocm", "hip", "metal", "tpu"})
        try:
            _cur_manifest = active_manifest(repo_root())
        except ManifestError:
            _cur_manifest = None
        if (
            _cur_manifest is not None
            and args.target in _cur_manifest.frameworks
            and args.target.strip().lower() not in _KNOWN_HW_TARGETS
        ):
            print(
                f"ERROR: --target '{args.target}' matches a manifest project name, not hardware; "
                f"use `--framework {args.target}` (or positional `{args.target}`) for project selection "
                f"and `--target cpu|gpu|cuda|rocm|metal|tpu|v100|h200` for hardware.",
                file=sys.stderr,
            )
            return 2

        target = _resolve_target(args.target)
        seeds = tuple(101 * (i + 1) for i in range(max(1, int(args.seeds))))
        bmode = args.build_mode
        if bmode is None:
            if args.no_build:
                bmode = "never"
            elif args.build:
                bmode = "force"
            else:
                bmode = "auto"
        res = run_unified_check(
            framework=selected_fw,
            base=args.base,
            head=args.head,
            target=target,
            tier=args.tier,
            seeds=seeds,
            n_steps=int(args.steps),
            out_dir=args.out_dir,
            run_build=bool(args.build),
            build_mode=bmode,
            skip_delta=bool(args.skip_delta),
            skip_docs=bool(args.skip_docs),
            include_ad_fuzz=not bool(args.no_ad_fuzz),
            require_evidence=bool(args.require_evidence),
            profile_name=args.profile,
        )
        fmt = "json" if args.json else args.format
        if fmt == "json":
            print(json.dumps(res, indent=2))
        elif fmt == "markdown":
            print(res["markdown"])
        else:
            print(f"=== {prog} check ({', '.join(res['frameworks']) or 'none'}): {res['status']} (exit={res['exit_code']}) ===")
            for fw, steps_map in res["step_verdicts"].items():
                summary_s = ", ".join(f"{k}={v}" for k, v in steps_map.items())
                print(f"  [{fw}] {summary_s}")
            if res["diagnostics"]:
                print("  Diagnostics:")
                for d in res["diagnostics"][:8]:
                    loc = ""
                    if isinstance(d.get("primary"), dict) and d["primary"].get("path"):
                        loc = f" ({d['primary']['path']}:{d['primary'].get('line', 0)})"
                    print(f"    - [{d.get('code')}] {d.get('message')}{loc}")
            if res.get("evidence_dir"):
                print(f"  Retained logs/receipts: {res['evidence_dir']}")
            if res["markdown"]:
                print()
                print(res["markdown"])
        return int(res["exit_code"])

    if args.cmd == "explain":
        root = repo_root()
        standalone = detect_standalone_framework(root)
        m = active_manifest(root)
        if args.framework != "all":
            fws = [args.framework]
        elif standalone is not None:
            fws = [standalone]
        elif m is not None:
            fws = list(m.frameworks.keys())
        else:
            fws = []
        all_matches: List[Dict[str, Any]] = []
        blocks: List[str] = []
        for fw in fws:
            fdir = framework_root(fw, root=root)
            cfg = framework_config(fw, root=root)
            if fdir is None:
                continue
            ms = explain_symbol(
                fdir,
                args.query,
                framework_name=fw,
                generate_cmd=cfg.generate_cmd if cfg is not None else "",
                build_cmd=cfg.build_cmd if cfg is not None else "",
            )
            if ms:
                for item in ms:
                    item["framework"] = fw
                all_matches.extend(ms)
                blocks.append(format_explain_text(ms, args.query, fdir, edit_guide=bool(args.edit_guide)))
        if args.json:
            print(json.dumps({"query": args.query, "matches": all_matches}, indent=2))
            return 0 if all_matches else 1
        if not all_matches:
            print(f"No formula or verified symbol matching '{args.query}'.")
            return 1
        print("\n".join(blocks))
        return 0

    if args.cmd == "docs":
        root = repo_root()
        standalone = detect_standalone_framework(root)
        m = active_manifest(root)
        if args.framework != "all":
            fws = [args.framework]
        elif standalone is not None:
            fws = [standalone]
        elif m is not None:
            fws = list(m.frameworks.keys())
        else:
            print("ERROR: `hepqual docs` requires `hepqual.toml` or an explicit framework.", file=sys.stderr)
            return 2
        check_mode = bool(args.check) or not bool(args.write)
        any_fail = False
        for fw in fws:
            cfg = framework_config(fw, root=root)
            fdir = framework_root(fw, root=root)
            if fdir is None or cfg is None:
                continue
            aud = audit_directory(fdir, collect_witnesses=True)
            parity = load_parity_report(fdir, explicit_path=cfg.parity_path(root))
            out_dir = cfg.docs_path(root)
            if check_mode:
                drifts = check_docs_tree(aud, out_dir, title=cfg.title, parity_report=parity)
                if drifts:
                    any_fail = True
                    print(f"DRIFT [{fw}] in {out_dir} ({len(drifts)} file(s)):", file=sys.stderr)
                    for d in drifts[:10]:
                        print(f"  {d}", file=sys.stderr)
                else:
                    print(f"PASS [{fw}]: {out_dir.relative_to(root)} matches live source byte-for-byte.")
            else:
                written = write_docs_tree(aud, out_dir, title=cfg.title, parity_report=parity)
                print(f"WROTE [{fw}]: {out_dir.relative_to(root)}/ ({len(written)} files)")
        return 1 if any_fail else 0

    if args.cmd == "cuts":
        root = repo_root()
        if args.diff is not None:
            try:
                base_spec = load_cut_spec(args.diff[0])
                head_spec = load_cut_spec(args.diff[1])
            except (OSError, TypedCutValidationError) as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
                return 2
            res = diff_typed_cuts(base_spec, head_spec)
            if args.json:
                print(json.dumps(res, indent=2))
            else:
                print(res["markdown"], end="")
                if res["witnesses"]:
                    print("Boundary witnesses:")
                    for w in res["witnesses"]:
                        print(f"  - {w}")
            return 0

        default_cuts = root / "verikon" / "policies" / "wremnants_muon_cuts.json"
        if not default_cuts.is_file():
            default_cuts = root / "hepqual" / "policies" / "wremnants_muon_cuts.json"
        spec_path = args.spec or default_cuts
        try:
            spec = load_cut_spec(spec_path)
        except (OSError, TypedCutValidationError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

        default_md = root / "docs" / "verification" / "wremnants" / "CUTS.md"
        md_text = emit_cuts_markdown(spec)

        if args.vectors:
            print(json.dumps(generate_boundary_vectors(spec), indent=2))
            return 0

        acted = False
        if args.emit_rust is not None:
            rs_text = emit_verus_rust(spec)
            args.emit_rust.parent.mkdir(parents=True, exist_ok=True)
            args.emit_rust.write_text(rs_text, encoding="utf-8")
            print(f"WROTE Rust typed cuts: {args.emit_rust}")
            acted = True

        write_target = args.write_md or (default_md if args.write else None)
        if write_target is not None:
            write_target.parent.mkdir(parents=True, exist_ok=True)
            write_target.write_text(md_text, encoding="utf-8")
            print(f"WROTE Markdown typed cuts: {write_target}")
            acted = True

        check_target = args.check_md or (default_md if args.check else None)
        if check_target is not None:
            acted = True
            if not check_target.is_file():
                print(f"DRIFT: missing cut table {check_target}", file=sys.stderr)
                return 1
            existing = check_target.read_text(encoding="utf-8")
            if existing != md_text:
                print(f"DRIFT: {check_target} does not match {spec_path} byte-for-byte", file=sys.stderr)
                return 1
            print(f"PASS: {check_target} matches {spec_path} byte-for-byte.")

        if not acted:
            if args.json:
                print(json.dumps(spec, indent=2))
            else:
                print(md_text, end="")
        return 0

    if args.cmd == "verify":
        ok = verify_receipt(args.receipt_path)
        print(f"RECEIPT {'VALID' if ok else 'INVALID'}: {args.receipt_path}")
        return 0 if ok else 1

    if args.cmd == "hash":
        import hashlib
        from .native_bridge import native_sha256_file_checked

        fpath = args.file_path
        if not fpath.is_file():
            print(f"ERROR: file not found: {fpath}", file=sys.stderr)
            return 2
        nres = native_sha256_file_checked(fpath)
        if nres.is_error:
            print(f"ERROR: native hash bridge failed closed: {nres.error}", file=sys.stderr)
            return 2
        if nres.ok and nres.data is not None:
            digest = str(nres.data["sha256"]).lower()
            engine = "verus-native"
        else:
            digest = hashlib.sha256(fpath.read_bytes()).hexdigest().lower()
            engine = "python-hashlib"
        size_bytes = fpath.stat().st_size
        expected = args.expected_sha256.strip().lower() if args.expected_sha256 else None
        matched = True if expected is None else (digest == expected)
        payload = {
            "schema": 1,
            "path": str(fpath),
            "sha256": digest,
            "bytes": size_bytes,
            "matched": matched,
            "engine": engine,
        }
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            status = "MATCH" if matched else "MISMATCH"
            print(f"{digest}  {fpath} ({status}, {size_bytes} bytes, {engine})")
        return 0 if matched else 1

    if args.cmd == "compare":
        from .compare import compare_profiles

        report = compare_profiles(
            args.baseline,
            args.candidate,
            policy_path=args.policy,
            qual_baseline=args.qual_base,
            qual_candidate=args.qual_cand,
        )
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(
                f"=== {prog} compare [{report.get('framework', '?')}] "
                f"factor={report.get('attributed_factor')}: {report['verdict']} ({report.get('outcome', '')}) ==="
            )
            for c in report["checks"]:
                print(f"  [{c['verdict']}] {c['name']}: {c['detail']}")
            if report.get("cold_metrics"):
                cm = ", ".join(
                    f"{k}={v['baseline']:.2f}s->{v['candidate']:.2f}s ({v['ratio']:.2f}x)"
                    for k, v in report["cold_metrics"].items()
                )
                print(f"  cold: {cm}")
            br = report.get("bottleneck_report")
            if br:
                print(
                    f"  bottleneck(100-step): load={br['cold_load_share_100steps']:.1%}, "
                    f"compile={br['cold_compile_share_100steps']:.1%}, "
                    f"steady={br['steady_compute_share_100steps']:.1%}, "
                    f"eff_cores={br['effective_parallelism_cores']:.2f}, "
                    f"cpu_work_amp={br['cpu_work_amp']:.2f}x"
                )
        return 0 if report["verdict"] == "PASS" else (3 if report["verdict"] in ("INCONCLUSIVE", "MISSING_EVIDENCE") else 1)

    if args.cmd == "status":
        st = collect_repo_status(framework=args.framework)
        if args.json:
            print(json.dumps(st, indent=2))
        else:
            print(render_status_text(st, brand=prog))
        return 0

    if args.cmd == "review":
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

    if args.cmd == "delta":
        from .delta import capture_scenario_snapshot, compare_snapshots, run_git_delta

        adapters, adapter_errors = _load_adapters_or_exit()
        target = _resolve_target(args.target)
        if args.base_snap is not None and args.head_snap is not None:
            bs = json.loads(args.base_snap.read_text(encoding="utf-8"))
            hs = json.loads(args.head_snap.read_text(encoding="utf-8"))
            rep = compare_snapshots(bs, hs, framework=None if args.framework == "all" else args.framework)
            if args.receipt is not None:
                args.receipt.parent.mkdir(parents=True, exist_ok=True)
                args.receipt.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(json.dumps(rep, indent=2) if args.json else f"=== {prog} delta [{rep['framework']}]: {rep['verdict']} (max_rel={rep['max_rel_shift']:.2e}) ===")
            return 0 if rep["verdict"] == "PASS" else 1

        names = sorted(set(adapters.keys()) | set(adapter_errors.keys())) if args.framework == "all" else [args.framework]
        if not names:
            print("ERROR: no frameworks declared or loaded.", file=sys.stderr)
            return 2
        all_ok = True
        results: Dict[str, Any] = {}
        for name in names:
            if name in adapter_errors:
                print(f"ERROR: adapter '{name}' failed to load: {adapter_errors[name]}", file=sys.stderr)
                return 2
            if name not in adapters:
                print(f"ERROR: unknown framework '{name}' (available: {sorted(adapters)})", file=sys.stderr)
                return 2
            if args.snapshot_out is not None:
                snap = capture_scenario_snapshot(adapters[name], target, seed=int(args.seed), n_steps=int(args.steps), size=args.size)
                out_p = args.snapshot_out if len(names) == 1 else args.snapshot_out.with_name(f"{args.snapshot_out.stem}_{name}{args.snapshot_out.suffix}")
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(json.dumps(snap, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                results[name] = snap
                continue
            try:
                rep = run_git_delta(
                    adapters[name],
                    target,
                    base_rev=args.base,
                    head_rev=args.head,
                    seed=int(args.seed),
                    n_steps=int(args.steps),
                    size=args.size,
                )
            except Exception as exc:
                r_root = repo_root()
                d_rev, _, _, d_dirty = compute_source_identity(r_root, framework_root(name, root=r_root))
                rep = {
                    "schema": 1,
                    "kind": "delta",
                    "framework": name,
                    "git_revision": d_rev,
                    "worktree_dirty": d_dirty,
                    "verdict": "ERROR",
                    "detail": f"hepqual delta failed: {exc}",
                    "identical": False,
                    "max_rel_shift": None,
                }
            results[name] = rep
            if args.receipt is not None:
                out_p = args.receipt if len(names) == 1 else args.receipt.with_name(f"{args.receipt.stem}_{name}{args.receipt.suffix}")
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            if rep["verdict"] != "PASS":
                all_ok = False
        if args.json:
            print(json.dumps(results, indent=2))
        elif args.snapshot_out is None:
            for name, rdict in results.items():
                print(f"=== {prog} delta [{name}]: {rdict['verdict']} (identical={rdict.get('identical')}, max_rel={rdict.get('max_rel_shift')}) ===")
                for c in rdict.get("checks", []):
                    print(f"  [{c['verdict']}] {c['name']}: {c['detail']}")
        return 0 if all_ok else 1

    if args.cmd == "bench":
        from .bench import run_measured_bench
        from .perf import run_structural_perf

        if args.profile and args.mode == "structural":
            print("ERROR: `--profile` is only supported with `--mode measured` (real-workload measurement).", file=sys.stderr)
            return 2
        if args.remote:
            if args.framework == "all":
                print("ERROR: `hepqual bench --remote <name>` requires a single framework, not 'all'.", file=sys.stderr)
                return 2
            if args.receipt is None:
                print("ERROR: `hepqual bench --remote <name>` requires --receipt <local_path>.", file=sys.stderr)
                return 2
            fwd = ["bench", args.framework, "--mode", args.mode, "--tier", args.tier, "--target", args.target, "--pairs", str(args.pairs), "--threads", str(args.threads)]
            if args.profile:
                fwd.extend(["--profile", args.profile])
            if args.allow_local:
                fwd.append("--allow-local")
            try:
                rres = execute_remote(
                    args.remote,
                    fwd,
                    local_receipt_path=args.receipt,
                    expected_framework=args.framework,
                    expected_target=args.target,
                    local_config_file=args.local_config,
                    allow_dirty_advisory=bool(args.allow_dirty_advisory),
                )
            except (RemoteError, ManifestError) as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
                return 2
            print(json.dumps(rres["receipt"], indent=2) if args.json else f"=== hepqual remote bench [{args.framework}] -> {args.receipt}: {rres['receipt'].get('verdict')} ===")
            return 0 if rres["receipt"].get("verdict") == "PASS" else 1

        adapters, adapter_errors = _load_adapters_or_exit()
        target = _resolve_target(args.target)
        names = sorted(set(adapters.keys()) | set(adapter_errors.keys())) if args.framework == "all" else [args.framework]
        if not names:
            print("ERROR: no frameworks declared or loaded.", file=sys.stderr)
            return 2
        thread_list = [int(x.strip()) for x in str(args.threads).split(",") if x.strip()] or [1]
        cur_rev = _git_out(["rev-parse", "HEAD"], cwd=repo_root())
        all_ok = True
        profiles: Dict[str, Any] = {}
        for name in names:
            if name in adapter_errors:
                print(f"ERROR: adapter '{name}' failed to load: {adapter_errors[name]}", file=sys.stderr)
                return 2
            if name not in adapters:
                print(f"ERROR: unknown framework '{name}' (available: {sorted(adapters)})", file=sys.stderr)
                return 2
            qual_sha = ""
            if args.qual_receipt is not None:
                if not verify_receipt(args.qual_receipt):
                    print(f"ERROR: invalid qualification receipt {args.qual_receipt}", file=sys.stderr)
                    return 1
                qdata = json.loads(args.qual_receipt.read_text(encoding="utf-8"))
                q_rev = str(qdata.get("git_revision", ""))
                rev_ok = (not cur_rev or cur_rev == "unknown" or not q_rev or q_rev == "unknown" or q_rev == cur_rev)
                if (
                    qdata.get("verdict") == "PASS"
                    and qdata.get("framework") == name
                    and str(qdata.get("target", "")) == target.name
                    and rev_ok
                ):
                    qual_sha = str(qdata.get("receipt_sha256", ""))
                else:
                    print(
                        f"ERROR: qualification receipt {args.qual_receipt} does not match framework={name}, target={target.name}, rev={cur_rev[:8]}",
                        file=sys.stderr,
                    )
                    return 1
            elif args.mode == "measured":
                # Auto-qualify before Lane 2 measurement so every profile carries a valid qualification_sha256
                qrec = qualify_framework(adapters[name], target, tier="pr", seeds=(101,), n_steps=4, profile_name=args.profile)
                if qrec.verdict == "PASS":
                    qual_sha = str(qrec.receipt_sha256)

            if args.mode == "structural":
                prof = run_structural_perf(
                    adapters[name],
                    target,
                    tier=args.tier,
                    policy_path=args.policy,
                    qualification_sha256=qual_sha,
                )
            else:
                prof = run_measured_bench(
                    adapters[name],
                    target,
                    tier=args.tier,
                    pairs=int(args.pairs),
                    threads=thread_list,
                    policy_path=args.policy,
                    qualification_sha256=qual_sha,
                    allow_local=bool(args.allow_local),
                    profile_name=args.profile,
                )
            profiles[name] = prof.to_dict()
            if args.receipt is not None:
                out_p = args.receipt if len(names) == 1 else args.receipt.with_name(f"{args.receipt.stem}_{name}{args.receipt.suffix}")
                save_receipt(prof, out_p)  # type: ignore[arg-type]
            if prof.verdict != "PASS":
                all_ok = False

        if args.json:
            print(json.dumps(profiles, indent=2))
        else:
            for name, pdict in profiles.items():
                print(f"=== hepqual bench [{name}] ({pdict['mode']}/{pdict['target']}/{pdict['tier']}): {pdict['verdict']} ===")
                for c in pdict["checks"]:
                    print(f"  [{c['verdict']}] {c['name']}: {c['detail']}")
                print(f"  receipt_sha256: {pdict['receipt_sha256'][:16]}...")
        return 0 if all_ok else 1

    # `run` command
    if args.remote:
        if args.framework == "all":
            print("ERROR: `hepqual run --remote <name>` requires a single framework, not 'all'.", file=sys.stderr)
            return 2
        if args.receipt is None:
            print("ERROR: `hepqual run --remote <name>` requires --receipt <local_path>.", file=sys.stderr)
            return 2
        fwd = ["run", args.framework, "--tier", args.tier, "--target", args.target, "--seeds", str(args.seeds), "--steps", str(args.steps)]
        if args.profile:
            fwd.extend(["--profile", args.profile])
        try:
            rres = execute_remote(
                args.remote,
                fwd,
                local_receipt_path=args.receipt,
                expected_framework=args.framework,
                expected_target=args.target,
                local_config_file=args.local_config,
                allow_dirty_advisory=bool(args.allow_dirty_advisory),
            )
        except (RemoteError, ManifestError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(rres["receipt"], indent=2) if args.json else f"=== hepqual remote run [{args.framework}] -> {args.receipt}: {rres['receipt'].get('verdict')} ===")
        return 0 if rres["receipt"].get("verdict") == "PASS" else 1

    adapters, adapter_errors = _load_adapters_or_exit()
    target = _resolve_target(args.target)
    names = sorted(set(adapters.keys()) | set(adapter_errors.keys())) if args.framework == "all" else [args.framework]
    if not names:
        print("ERROR: no frameworks declared or loaded.", file=sys.stderr)
        return 2
    seeds = tuple(101 * (i + 1) for i in range(max(1, int(args.seeds))))

    all_ok = True
    receipts: Dict[str, Any] = {}
    for name in names:
        if name in adapter_errors:
            print(f"ERROR: adapter '{name}' failed to load: {adapter_errors[name]}", file=sys.stderr)
            return 2
        if name not in adapters:
            print(f"ERROR: unknown framework '{name}' (available: {sorted(adapters)})", file=sys.stderr)
            return 2
        rec = qualify_framework(
            adapters[name],
            target,
            tier=args.tier,
            seeds=seeds,
            n_steps=int(args.steps),
            sign_key=args.sign_key,
            profile_name=args.profile,
        )
        receipts[name] = rec.to_dict()
        if args.receipt is not None:
            out_p = args.receipt if len(names) == 1 else args.receipt.with_name(f"{args.receipt.stem}_{name}{args.receipt.suffix}")
            save_receipt(rec, out_p)
        if rec.verdict != "PASS":
            all_ok = False

    if args.json:
        print(json.dumps(receipts, indent=2))
    else:
        for name, rdict in receipts.items():
            print(f"=== {prog} [{name}] ({rdict['target']}/{rdict['tier']}): {rdict['verdict']} ===")
            for c in rdict["checks"]:
                print(f"  [{c['verdict']}] {c['name']}: {c['detail']}")
            print(f"  receipt_sha256: {rdict['receipt_sha256'][:16]}...")
    return 0 if all_ok else 1
