"""Command-line entry point for the universal `hepqual` qualification harness."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .adapters import load_adapters
from .audit import audit_directory, check_docs_tree, explain_symbol, format_explain_text, load_parity_report, write_docs_tree
from .bench import run_measured_bench
from .check import run_unified_check
from .compare import compare_profiles
from .contracts import CheckResult, FrameworkSpec, MissingArtifactError, Target
from .delta import capture_scenario_snapshot, compare_snapshots, run_git_delta
from .fuzz import run_fault_injection, run_trajectory_fuzz
from .guards import run_all_guards
from .hardware import detect_hardware_fingerprint, qualify_full_executables, target_matches_runtime
from .numerics import check_derivative_identities, multi_scale_taylor_check
from .paths import active_manifest, detect_standalone_framework, framework_config, framework_root, repo_root
from .perf import run_structural_perf
from .receipts import _git_out, build_receipt, combine_verdicts, save_receipt, verify_receipt
from .review import build_review_manifest, render_compact_card
from .status import collect_repo_status, render_status_text


def _resolve_target(name: str) -> Target:
    low = name.strip().lower()
    if low == "cpu":
        return Target(name="cpu", platform="cpu")
    return Target(name=low, platform="gpu")


def qualify_framework(
    spec: FrameworkSpec,
    target: Target,
    *,
    tier: str = "pr",
    seeds: Sequence[int] = (101, 202),
    n_steps: int = 6,
    sign_key: Optional[Path] = None,
) -> Any:
    hw = detect_hardware_fingerprint()
    checks: List[CheckResult] = []
    exec_configs: List[Dict[str, Any]] = []
    limitations: List[str] = []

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


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Universal qualification harness (`hepqual`) for verified-hep.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run qualification suite for one framework or 'all'")
    p_run.add_argument("framework", help="Framework name or 'all'")
    p_run.add_argument("--tier", choices=["pr", "nightly", "release"], default="pr")
    p_run.add_argument("--target", default="cpu", help="Named target hardware: cpu, v100, h200, gpu")
    p_run.add_argument("--seeds", type=int, default=2)
    p_run.add_argument("--steps", type=int, default=6)
    p_run.add_argument("--receipt", type=Path, default=None)
    p_run.add_argument("--sign-key", type=Path, default=None)
    p_run.add_argument("--json", action="store_true")

    p_guard = sub.add_parser("guard", help="Run anti-creep architectural, emit_jax translation, and optional AD-NaN guards")
    p_guard.add_argument("--framework", default="all", help="Framework scope or 'all'")
    p_guard.add_argument("--ad-fuzz", action="store_true", help="Also probe all emitted JAX kernels & AD-singularity corners")
    p_guard.add_argument("--json", action="store_true")

    p_ver = sub.add_parser("verify", help="Verify canonical sha256 digest of a saved receipt")
    p_ver.add_argument("receipt_path", type=Path)

    p_bench = sub.add_parser("bench", help="Run Lane 1 (structural) or Lane 2 (measured) performance profiling")
    p_bench.add_argument("framework", help="Framework name or 'all'")
    p_bench.add_argument("--mode", choices=["structural", "measured"], default="structural")
    p_bench.add_argument("--tier", choices=["pr", "nightly", "release"], default="pr")
    p_bench.add_argument("--target", default="cpu", help="Named target hardware: cpu, v100, h200, gpu")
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

    p_rev = sub.add_parser("review", help="Aggregate verus-audit & hepqual receipts into one 3-row GitHub PR Review Card")
    p_rev.add_argument("--base", required=True, help="Base git revision")
    p_rev.add_argument("--head", default="WORKTREE", help="Head git revision or WORKTREE")
    p_rev.add_argument("--repo", type=Path, default=None)
    p_rev.add_argument("--evidence-dir", type=Path, default=None)
    p_rev.add_argument("--require-evidence", action="store_true", help="Fail closed if any touched framework is missing CI receipts")
    p_rev.add_argument("--narrate", action="store_true")
    p_rev.add_argument("--summary-file", type=Path, default=None)
    p_rev.add_argument("--json-out", type=Path, default=None)
    p_rev.add_argument("--markdown-out", type=Path, default=None)

    p_st = sub.add_parser("status", help="One-screen human inspection of current repository proofs, budgets, and docs")
    p_st.add_argument("--framework", default="all", help="Framework name or 'all'")
    p_st.add_argument("--json", action="store_true")

    p_chk = sub.add_parser("check", help="Run the unified PR gate loop (build/guard/run/bench/delta/docs/review) in one command")
    p_chk.add_argument("framework", nargs="?", default="auto", help="Framework name, 'all', or 'auto' (touched frameworks)")
    p_chk.add_argument("--base", default="HEAD", help="Base git revision (e.g. main or HEAD~1)")
    p_chk.add_argument("--head", default="WORKTREE", help="Head git revision or WORKTREE")
    p_chk.add_argument("--target", default="cpu", help="Named target hardware: cpu, v100, h200, gpu")
    p_chk.add_argument("--tier", choices=["pr", "nightly", "release"], default="pr")
    p_chk.add_argument("--seeds", type=int, default=2)
    p_chk.add_argument("--steps", type=int, default=6)
    p_chk.add_argument("--out-dir", type=Path, default=None, help="Directory to keep generated receipts")
    p_chk.add_argument("--build", action="store_true", help="Also run framework Verus build_cmd from hepqual.toml")
    p_chk.add_argument("--skip-delta", action="store_true", help="Skip base-vs-head numerical delta check")
    p_chk.add_argument("--skip-docs", action="store_true", help="Skip verification docs drift check")
    p_chk.add_argument("--no-ad-fuzz", action="store_true", help="Skip 200-kernel AD-NaN corner fuzzer")
    p_chk.add_argument("--require-evidence", action="store_true", help="Fail closed if any required CI receipt is missing")
    p_chk.add_argument("--json", action="store_true")

    p_exp = sub.add_parser("explain", help="Terminal lookup for any physics formula, model, or verified Rust symbol")
    p_exp.add_argument("query", type=str, help="Substring of kernel name, model name, or Rust symbol (e.g. tanh2)")
    p_exp.add_argument("--framework", default="all", help="Optional framework scope (default: auto/all)")
    p_exp.add_argument("--json", action="store_true")

    p_docs = sub.add_parser("docs", help="Check or regenerate zero-drift task-first verification docs")
    p_docs.add_argument("framework", nargs="?", default="all", help="Framework name or 'all'")
    p_docs.add_argument("--check", action="store_true", help="Verify docs match live source byte-for-byte")
    p_docs.add_argument("--write", action="store_true", help="Regenerate docs in place from hepqual.toml")

    args = ap.parse_args(argv)

    if args.cmd == "guard":
        res = run_all_guards(framework=args.framework, include_ad_fuzz=bool(args.ad_fuzz))
        verdict = combine_verdicts(res)
        if args.json:
            print(json.dumps({"verdict": verdict, "checks": [c.to_dict() for c in res]}, indent=2))
        else:
            print(f"=== hepqual guard: {verdict} ===")
            for c in res:
                print(f"  [{c.verdict}] {c.name}: {c.detail}")
        return 0 if verdict == "PASS" else 1

    if args.cmd == "check":
        target = _resolve_target(args.target)
        seeds = tuple(101 * (i + 1) for i in range(max(1, int(args.seeds))))
        res = run_unified_check(
            framework=args.framework,
            base=args.base,
            head=args.head,
            target=target,
            tier=args.tier,
            seeds=seeds,
            n_steps=int(args.steps),
            out_dir=args.out_dir,
            run_build=bool(args.build),
            skip_delta=bool(args.skip_delta),
            skip_docs=bool(args.skip_docs),
            include_ad_fuzz=not bool(args.no_ad_fuzz),
            require_evidence=bool(args.require_evidence),
        )
        if args.json:
            print(json.dumps(res["manifest"], indent=2))
        else:
            print(f"=== hepqual check ({', '.join(res['frameworks'])}) ===")
            for fw, steps in res["step_verdicts"].items():
                summary_s = ", ".join(f"{k}={v}" for k, v in steps.items())
                print(f"  [{fw}] {summary_s}")
            if res["markdown"]:
                print()
                print(res["markdown"])
        return 1 if res["manifest"]["ci_blocked"] else 0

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
            fws = ["scetlib", "rabbit", "narf", "guinea-pig", "egm_tnp", "recoil"]
        all_matches: List[Dict[str, Any]] = []
        blocks: List[str] = []
        for fw in fws:
            fdir = framework_root(fw, root=root)
            if fdir is None:
                continue
            ms = explain_symbol(fdir, args.query)
            if ms:
                for item in ms:
                    item["framework"] = fw
                all_matches.extend(ms)
                blocks.append(format_explain_text(ms, args.query, fdir))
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

    if args.cmd == "verify":
        ok = verify_receipt(args.receipt_path)
        print(f"RECEIPT {'VALID' if ok else 'INVALID'}: {args.receipt_path}")
        return 0 if ok else 1

    if args.cmd == "compare":
        report = compare_profiles(args.baseline, args.candidate, policy_path=args.policy)
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(f"=== hepqual compare [{report.get('framework', '?')}] factor={report.get('attributed_factor')}: {report['verdict']} ===")
            for c in report["checks"]:
                print(f"  [{c['verdict']}] {c['name']}: {c['detail']}")
            br = report.get("bottleneck_report")
            if br:
                print(
                    f"  bottleneck(100-step): load={br['cold_load_share_100steps']:.1%}, "
                    f"compile={br['cold_compile_share_100steps']:.1%}, "
                    f"steady={br['steady_compute_share_100steps']:.1%}, "
                    f"eff_cores={br['effective_parallelism_cores']:.2f}, "
                    f"cpu_work_amp={br['cpu_work_amp']:.2f}x"
                )
        return 0 if report["verdict"] == "PASS" else 1

    if args.cmd == "status":
        st = collect_repo_status(framework=args.framework)
        if args.json:
            print(json.dumps(st, indent=2))
        else:
            print(render_status_text(st))
        return 0

    if args.cmd == "review":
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

    if args.cmd == "delta":
        adapters = load_adapters()
        target = _resolve_target(args.target)
        if args.base_snap is not None and args.head_snap is not None:
            bs = json.loads(args.base_snap.read_text(encoding="utf-8"))
            hs = json.loads(args.head_snap.read_text(encoding="utf-8"))
            rep = compare_snapshots(bs, hs, framework=None if args.framework == "all" else args.framework)
            if args.receipt is not None:
                args.receipt.parent.mkdir(parents=True, exist_ok=True)
                args.receipt.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(json.dumps(rep, indent=2) if args.json else f"=== hepqual delta [{rep['framework']}]: {rep['verdict']} (max_rel={rep['max_rel_shift']:.2e}) ===")
            return 0 if rep["verdict"] == "PASS" else 1

        names = list(adapters.keys()) if args.framework == "all" else [args.framework]
        all_ok = True
        results: Dict[str, Any] = {}
        for name in names:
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
                rep = {
                    "schema": 1,
                    "kind": "delta",
                    "framework": name,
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
                print(f"=== hepqual delta [{name}]: {rdict['verdict']} (identical={rdict.get('identical')}, max_rel={rdict.get('max_rel_shift')}) ===")
                for c in rdict.get("checks", []):
                    print(f"  [{c['verdict']}] {c['name']}: {c['detail']}")
        return 0 if all_ok else 1

    if args.cmd == "bench":
        adapters = load_adapters()
        target = _resolve_target(args.target)
        names = list(adapters.keys()) if args.framework == "all" else [args.framework]
        thread_list = [int(x.strip()) for x in str(args.threads).split(",") if x.strip()] or [1]
        cur_rev = _git_out(["rev-parse", "HEAD"], cwd=repo_root())
        all_ok = True
        profiles: Dict[str, Any] = {}
        for name in names:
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
                qrec = qualify_framework(adapters[name], target, tier="pr", seeds=(101,), n_steps=4)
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

    adapters = load_adapters()
    target = _resolve_target(args.target)
    names = list(adapters.keys()) if args.framework == "all" else [args.framework]
    seeds = tuple(101 * (i + 1) for i in range(max(1, int(args.seeds))))

    all_ok = True
    receipts: Dict[str, Any] = {}
    for name in names:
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
            print(f"=== hepqual [{name}] ({rdict['target']}/{rdict['tier']}): {rdict['verdict']} ===")
            for c in rdict["checks"]:
                print(f"  [{c['verdict']}] {c['name']}: {c['detail']}")
            print(f"  receipt_sha256: {rdict['receipt_sha256'][:16]}...")
    return 0 if all_ok else 1
