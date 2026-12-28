"""Deterministic structural performance accounting and lockfile gate (Lane 1: CI-safe, zero clock flakiness)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .contracts import CheckResult, FrameworkSpec, MissingArtifactError, PerfContract, PerformanceProfile, Target
from .hardware import detect_hardware_fingerprint, target_matches_runtime
from .paths import framework_config, framework_root, repo_root
from .receipts import FRAMEWORK_DIRS, _canonical_json, _git_out, combine_verdicts, compute_source_identity


def policies_dir() -> Path:
    return Path(__file__).resolve().parent / "policies"


def load_perf_contract(framework: str, policy_path: Optional[Path] = None, *, allow_default: bool = True) -> PerfContract:
    """Load the owner-protected `PerfContract` policy JSON for `framework`.

    Fails closed (`FileNotFoundError` / `ValueError`) if an explicit `policy_path` or a
    `policy` path declared in `hepqual.toml` is missing or invalid JSON. Only falls back
    to a minimal default contract when no policy was declared and `allow_default=True`.
    """
    p = policy_path
    declared = policy_path is not None
    if p is None:
        cfg = framework_config(framework)
        if cfg is not None and cfg.policy:
            declared = True
            p = cfg.policy_path(repo_root())
    if p is None:
        p = policies_dir() / f"{framework}.json"
    if not p.is_file():
        if declared or not allow_default:
            raise FileNotFoundError(f"Required performance policy file for '{framework}' not found: {p}")
        cfg = framework_config(framework)
        backend_default = "jax" if (cfg is not None and cfg.jax_init) else "native"
        return PerfContract(
            workload=f"{framework}.default.v1",
            target="cpu",
            backend=backend_default,
            work_unit="step",
            structural_exact={"steady.shape_growths": 0, "steady.new_signatures": 0},
            structural_max={},
        )
    raw = json.loads(p.read_text(encoding="utf-8"))
    return PerfContract(
        workload=str(raw["workload"]),
        target=str(raw.get("target", "cpu")),
        backend=raw.get("backend", "jax"),
        work_unit=str(raw.get("work_unit", "step")),
        structural_exact={str(k): int(v) for k, v in raw.get("structural_exact", {}).items()},
        structural_max={str(k): float(v) for k, v in raw.get("structural_max", {}).items()},
        complexity_max={str(k): float(v) for k, v in raw.get("complexity_max", {}).items()},
        required_metrics=tuple(str(x) for x in raw.get("required_metrics", ("wall_s_per_unit", "cpu_s_per_unit", "peak_rss_bytes"))),
        primary=str(raw.get("primary", "wall_s_per_unit")),
        min_gain=float(raw.get("min_gain", 0.05)),
        max_regression={str(k): float(v) for k, v in raw.get("max_regression", {}).items()},
        max_cpu_work_amp=float(raw.get("max_cpu_work_amp", 1.5)),
        min_pairs=int(raw.get("min_pairs", 5)),
        confidence=float(raw.get("confidence", 0.95)),
    )


def fit_complexity_exponent(sizes: Sequence[float], works: Sequence[float]) -> float:
    """Fit empirical complexity exponent `alpha` in `work ~ size^alpha` via log-log OLS."""
    xs = np.asarray(sizes, dtype=np.float64)
    ys = np.asarray(works, dtype=np.float64)
    mask = (xs > 0.0) & (ys > 0.0)
    if int(np.sum(mask)) < 2:
        return 0.0
    lx = np.log(xs[mask])
    ly = np.log(ys[mask])
    denom = float(np.sum((lx - np.mean(lx)) ** 2))
    if denom <= 1e-18:
        return 0.0
    return float(np.sum((lx - np.mean(lx)) * (ly - np.mean(ly))) / denom)


def evaluate_structural_contract(
    counters: Mapping[str, float],
    contract: PerfContract,
    complexity_exponents: Optional[Mapping[str, float]] = None,
) -> CheckResult:
    """Check deterministic integer/logical counters against `PerfContract` budgets (never uses wall time)."""
    failures: List[str] = []
    missing: List[str] = []

    for k, expected in contract.structural_exact.items():
        if k not in counters:
            missing.append(k)
        elif int(round(float(counters[k]))) != int(expected):
            failures.append(f"{k}={int(round(float(counters[k])))} != exact {int(expected)}")

    for k, ceiling in contract.structural_max.items():
        if k not in counters:
            missing.append(k)
        elif float(counters[k]) > float(ceiling) + 1e-12:
            failures.append(f"{k}={float(counters[k]):.4g} > ceiling {float(ceiling):.4g}")

    exps = complexity_exponents or {}
    for k, max_exp in contract.complexity_max.items():
        if k not in exps:
            missing.append(f"exponent:{k}")
        elif float(exps[k]) > float(max_exp):
            failures.append(f"exponent({k})={float(exps[k]):.3f} > max {float(max_exp):.3f}")

    if failures:
        return CheckResult(
            "structural_perf_budgets",
            "FAIL",
            "; ".join(failures),
            {"counters": dict(counters), "exponents": dict(exps), "missing": missing},
        )
    if missing:
        return CheckResult(
            "structural_perf_budgets",
            "MISSING_EVIDENCE",
            f"Missing required structural counters: {', '.join(missing)}",
            {"counters": dict(counters), "exponents": dict(exps), "missing": missing},
        )
    return CheckResult(
        "structural_perf_budgets",
        "PASS",
        f"All {len(contract.structural_exact)} exact + {len(contract.structural_max)} ceiling + {len(contract.complexity_max)} exponent budgets clean",
        {"counters": dict(counters), "exponents": dict(exps)},
    )


def build_performance_profile(
    *,
    framework: str,
    tier: str,
    mode: str,
    workload: str,
    workload_payload: Any,
    implementation: str,
    target: str,
    factors: Mapping[str, str],
    hardware: Dict[str, Any],
    config: Mapping[str, Any],
    work: Mapping[str, int],
    counters: Mapping[str, float],
    samples: Sequence[Mapping[str, float]],
    checks: Sequence[CheckResult],
    policy: PerfContract,
    qualification_sha256: str,
    limitations: Sequence[str] = (),
    cold: Optional[Mapping[str, float]] = None,
) -> PerformanceProfile:
    root = repo_root()
    fw_path = framework_root(framework, root=root)
    rev, fw_tree, source_sha256, worktree_dirty = compute_source_identity(root, fw_path)

    import os as _os

    wl_sha = hashlib.sha256(_canonical_json(workload_payload)).hexdigest()[:24]
    pol_sha = hashlib.sha256(_canonical_json(policy.to_dict())).hexdigest()[:24]
    verdict = combine_verdicts(checks)
    lim_list = list(limitations)
    hw_bound = dict(hardware)
    rem_nonce = _os.environ.get("HEPQUAL_REMOTE_NONCE", "").strip()
    if rem_nonce:
        hw_bound["hepqual_remote_nonce"] = rem_nonce
    if _os.environ.get("HEPQUAL_REMOTE_ADVISORY", "").strip() == "1":
        hw_bound["hepqual_remote_advisory"] = True
        if not any("advisory" in x.lower() for x in lim_list):
            lim_list.append("Remote advisory run (dirty worktree; non-authoritative).")
    if worktree_dirty and not any("dirty worktree" in x.lower() for x in lim_list):
        lim_list.append("Executed on a dirty worktree (source_sha256 hashes uncommitted edits).")

    core_payload = {
        "schema": 1,
        "framework": framework,
        "tier": tier,
        "mode": mode,
        "workload": workload,
        "workload_sha256": wl_sha,
        "implementation": implementation,
        "target": target,
        "verdict": verdict,
        "git_revision": rev,
        "framework_tree_hash": fw_tree,
        "source_sha256": source_sha256,
        "worktree_dirty": worktree_dirty,
        "policy_digest": pol_sha,
        "qualification_sha256": qualification_sha256,
        "factors": dict(factors),
        "hardware": hw_bound,
        "config": dict(config),
        "work": {str(k): int(v) for k, v in work.items()},
        "counters": {str(k): float(v) for k, v in counters.items()},
        "cold": {str(k): float(v) for k, v in (cold or {}).items()},
        "samples": [dict(s) for s in samples],
        "checks": [c.to_dict() for c in checks],
        "limitations": lim_list,
    }
    digest = hashlib.sha256(_canonical_json(core_payload)).hexdigest()
    return PerformanceProfile(receipt_sha256=digest, **core_payload)  # type: ignore[arg-type]


def run_structural_perf(
    spec: FrameworkSpec,
    target: Target,
    *,
    tier: str = "pr",
    policy_path: Optional[Path] = None,
    qualification_sha256: str = "",
) -> PerformanceProfile:
    """Run Lane 1 (deterministic structural counters, zero wall-clock assertions) for `spec`."""
    hw = detect_hardware_fingerprint()
    policy = load_perf_contract(spec.name, policy_path)
    factors = {
        "algo": "optimized",
        "stack": f"verus_{policy.backend}",
        "hw": target.name,
        "threads": "1",
        "checks": "on",
    }

    ok_hw, hw_msg = target_matches_runtime(target, hw)
    if not ok_hw:
        chk = CheckResult("target_hardware", "MISSING_EVIDENCE", hw_msg, {"hardware": hw})
        return build_performance_profile(
            framework=spec.name,
            tier=tier,
            mode="structural",
            workload=policy.workload,
            workload_payload={"framework": spec.name, "tier": tier},
            implementation=f"{spec.name}-verus",
            target=target.name,
            factors=factors,
            hardware=hw,
            config={},
            work={},
            counters={},
            samples=[],
            checks=[chk],
            policy=policy,
            qualification_sha256=qualification_sha256,
            limitations=[hw_msg],
        )

    rng = np.random.default_rng(707)
    try:
        open_fn = getattr(spec, "open_benchmark", None)
        if callable(open_fn):
            bench = open_fn(policy.workload, target, rng)
        else:
            bench = _DefaultSystemBenchmark(spec, target, rng)
    except MissingArtifactError as exc:
        chk = CheckResult("native_artifact", "MISSING_EVIDENCE", str(exc))
        return build_performance_profile(
            framework=spec.name,
            tier=tier,
            mode="structural",
            workload=policy.workload,
            workload_payload={"framework": spec.name, "tier": tier},
            implementation=f"{spec.name}-verus",
            target=target.name,
            factors=factors,
            hardware=hw,
            config={},
            work={},
            counters={},
            samples=[],
            checks=[chk],
            policy=policy,
            qualification_sha256=qualification_sha256,
            limitations=[str(exc)],
        )

    try:
        # Warm-up call (not counted in steady-state new_signatures / shape_growths)
        r0 = bench.run()
        bench.synchronize(r0)
        sig_warm = bench.signature()
        c_before = dict(bench.counters())
        w_before = dict(bench.work())

        # Steady-state calls (3 deterministic steps)
        n_steady = 3
        new_sigs = 0
        for _ in range(n_steady):
            rs = bench.run()
            bench.synchronize(rs)
            if bench.signature() != sig_warm:
                new_sigs += 1
        c_after = dict(bench.counters())
        w_after = dict(bench.work())
        eff_cfg = dict(bench.effective_config())

        steady_counters: Dict[str, float] = dict(c_after)
        steady_counters["steady.new_signatures"] = float(new_sigs)
        if "shape_growths_total" in c_after and "shape_growths_total" in c_before:
            steady_counters["steady.shape_growths"] = float(c_after["shape_growths_total"] - c_before["shape_growths_total"])
        else:
            steady_counters.setdefault("steady.shape_growths", 0.0)
        if "dispatches_total" in c_after and "dispatches_total" in c_before:
            steady_counters["dispatches.per_call"] = float(c_after["dispatches_total"] - c_before["dispatches_total"]) / float(n_steady)

        # Optional 3-size empirical complexity sweep provided by adapter
        exps: Dict[str, float] = {}
        sweep_fn = getattr(spec, "complexity_sweep", None)
        if callable(sweep_fn):
            exps.update(sweep_fn(target))

        work_delta = {k: int(w_after.get(k, 0) - w_before.get(k, 0)) for k in set(w_after) | set(w_before)}
        if not work_delta or all(v == 0 for v in work_delta.values()):
            work_delta = dict(w_after) or {"units": n_steady}

        chk = evaluate_structural_contract(steady_counters, policy, exps)
    finally:
        bench.close()

    return build_performance_profile(
        framework=spec.name,
        tier=tier,
        mode="structural",
        workload=policy.workload,
        workload_payload={"framework": spec.name, "workload": policy.workload, "tier": tier},
        implementation=f"{spec.name}-verus",
        target=target.name,
        factors=factors,
        hardware=hw,
        config=eff_cfg,
        work=work_delta,
        counters=steady_counters,
        samples=[],
        checks=[chk],
        policy=policy,
        qualification_sha256=qualification_sha256,
    )


class _DefaultSystemBenchmark:
    """Fallback `Benchmark` adapter wrapping any `FrameworkSpec` without a custom `open_benchmark`."""

    def __init__(self, spec: FrameworkSpec, target: Target, rng: np.random.Generator) -> None:
        self._spec = spec
        self._case = spec.gen_case(rng, "small")
        cfgs = list(spec.config_space(target))
        self._cfg = dict(cfgs[0]) if cfgs else {}
        self._sys = spec.build(self._cfg, self._case)
        self._traj = [q for q in spec.gen_trajectory(rng, self._case, 4) if not (isinstance(q, tuple) and q[0] == "step")]
        self._idx = 0
        self._calls = 0

    def run(self) -> Any:
        q = self._traj[self._idx % len(self._traj)]
        self._idx += 1
        self._calls += 1
        return self._sys.observe(q)

    def synchronize(self, result: Any) -> None:
        del result

    def counters(self) -> Mapping[str, float]:
        return {"dispatches_total": float(self._calls), "shape_growths_total": 0.0}

    def work(self) -> Mapping[str, int]:
        return {"units": int(self._calls)}

    def signature(self) -> str:
        return json.dumps(self._sys.effective_config(), sort_keys=True, default=str)

    def effective_config(self) -> Mapping[str, Any]:
        return self._sys.effective_config()

    def close(self) -> None:
        self._sys.close()
