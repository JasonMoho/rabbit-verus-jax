"""Lane 2 dedicated-hardware performance measurement runner for `hepqual`."""

from __future__ import annotations

import os
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .contracts import CheckResult, FrameworkSpec, MissingArtifactError, PerformanceProfile, Target
from .hardware import detect_hardware_fingerprint, target_matches_runtime
from .perf import (
    _DefaultSystemBenchmark,
    build_performance_profile,
    evaluate_structural_contract,
    load_perf_contract,
)


def _cpu_seconds_total() -> float:
    """Aggregate process + child CPU-seconds (captures subprocesses like GUINEA-PIG)."""
    r_self = resource.getrusage(resource.RUSAGE_SELF)
    r_child = resource.getrusage(resource.RUSAGE_CHILDREN)
    return float(r_self.ru_utime + r_self.ru_stime + r_child.ru_utime + r_child.ru_stime)


def _peak_rss_bytes() -> int:
    """Return process peak RSS in bytes (normalized across macOS bytes vs Linux KiB)."""
    r_self = resource.getrusage(resource.RUSAGE_SELF)
    r_child = resource.getrusage(resource.RUSAGE_CHILDREN)
    raw = max(int(r_self.ru_maxrss), int(r_child.ru_maxrss))
    if sys.platform == "darwin":
        return raw
    return raw * 1024


def _peak_device_bytes(target: Optional[Target] = None) -> Optional[int]:
    """Query live accelerator peak memory bytes when running on GPU/TPU.

    Returns `None` if memory stats are unavailable on a non-CPU target (never silent `0`).
    """
    if target is not None and target.platform == "cpu":
        return 0
    try:
        import jax

        devs = jax.local_devices()
        if not devs or devs[0].platform == "cpu":
            return 0
        ms = devs[0].memory_stats()
        if ms and "peak_bytes_in_use" in ms:
            return int(ms["peak_bytes_in_use"])
        return None
    except Exception:
        return None if (target is not None and target.platform != "cpu") else 0


def _open_bench_with_threads(
    spec: FrameworkSpec,
    workload: str,
    target: Target,
    rng: np.random.Generator,
    *,
    threads: int,
    size: str,
) -> Any:
    open_fn = getattr(spec, "open_benchmark", None)
    if callable(open_fn):
        import inspect

        sig = inspect.signature(open_fn)
        kw: Dict[str, Any] = {}
        if "threads" in sig.parameters:
            kw["threads"] = int(threads)
        if "size" in sig.parameters:
            kw["size"] = str(size)
        return open_fn(workload, target, rng, **kw)
    return _DefaultSystemBenchmark(spec, target, rng)


def run_measured_bench(
    spec: FrameworkSpec,
    target: Target,
    *,
    tier: str = "nightly",
    pairs: int = 5,
    threads: Sequence[int] = (1,),
    policy_path: Optional[Path] = None,
    qualification_sha256: str = "",
    allow_local: bool = False,
    factors_override: Optional[Mapping[str, str]] = None,
    profile_name: Optional[str] = None,
) -> PerformanceProfile:
    """Execute Lane 2 hardware measurements on a dedicated host (fail closed on shared CI)."""
    hw = detect_hardware_fingerprint()
    resolved_prof = None
    eff_policy_path = policy_path
    if profile_name:
        from .profiles import ProfileHashMismatchError, ProfileMissingError, resolve_profile

        try:
            resolved_prof = resolve_profile(spec.name, profile_name)
            if eff_policy_path is None and resolved_prof.policy_path is not None:
                eff_policy_path = resolved_prof.policy_path
        except ProfileMissingError as exc:
            policy = load_perf_contract(spec.name, eff_policy_path)
            chk = CheckResult("profile_dataset", "MISSING_EVIDENCE", str(exc))
            return build_performance_profile(
                framework=spec.name, tier=tier, mode="measured", workload=f"{spec.name}.{profile_name}",
                workload_payload={"framework": spec.name, "profile": profile_name}, implementation=f"{spec.name}-verus",
                target=target.name, factors={"hw": target.name}, hardware=hw, config={}, work={}, counters={},
                samples=[], checks=[chk], policy=policy, qualification_sha256=qualification_sha256, limitations=[str(exc)],
            )
        except ProfileHashMismatchError as exc:
            policy = load_perf_contract(spec.name, eff_policy_path)
            chk = CheckResult("profile_integrity", "FAIL", str(exc))
            return build_performance_profile(
                framework=spec.name, tier=tier, mode="measured", workload=f"{spec.name}.{profile_name}",
                workload_payload={"framework": spec.name, "profile": profile_name}, implementation=f"{spec.name}-verus",
                target=target.name, factors={"hw": target.name}, hardware=hw, config={}, work={}, counters={},
                samples=[], checks=[chk], policy=policy, qualification_sha256=qualification_sha256, limitations=[str(exc)],
            )

    policy = load_perf_contract(spec.name, eff_policy_path)
    size = "large" if tier == "release" else "small"
    thread_list = [max(1, int(t)) for t in threads] or [1]
    primary_threads = int(thread_list[-1])

    factors: Dict[str, str] = {
        "algo": "optimized",
        "stack": f"verus_{policy.backend}",
        "hw": target.name,
        "threads": str(primary_threads),
        "checks": "on",
    }
    if factors_override:
        factors.update({str(k): str(v) for k, v in factors_override.items()})

    workload_label = f"{spec.name}.{profile_name}" if resolved_prof is not None else policy.workload
    workload_payload: Dict[str, Any] = (
        resolved_prof.workload_payload()
        if resolved_prof is not None
        else {"framework": spec.name, "workload": policy.workload, "size": size, "work_unit": policy.work_unit, "seed": 707}
    )

    ok_hw, hw_msg = target_matches_runtime(target, hw)
    if not ok_hw:
        chk = CheckResult("target_hardware", "MISSING_EVIDENCE", hw_msg, {"hardware": hw})
        return build_performance_profile(
            framework=spec.name,
            tier=tier,
            mode="measured",
            workload=policy.workload,
            workload_payload=workload_payload,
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

    is_dedicated = os.environ.get("HEPQUAL_DEDICATED", "").strip() == "1"
    if not is_dedicated and not allow_local:
        msg = "Lane 2 measured benchmark refused on non-dedicated host (set HEPQUAL_DEDICATED=1 or pass --allow-local)"
        chk = CheckResult("dedicated_hardware", "MISSING_EVIDENCE", msg, {"hardware": hw})
        return build_performance_profile(
            framework=spec.name,
            tier=tier,
            mode="measured",
            workload=policy.workload,
            workload_payload=workload_payload,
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
            limitations=[msg],
        )

    if not qualification_sha256:
        msg = "Measured PerformanceProfile requires a passing qualification_sha256 receipt digest"
        chk = CheckResult("qualification_binding", "MISSING_EVIDENCE", msg)
        return build_performance_profile(
            framework=spec.name,
            tier=tier,
            mode="measured",
            workload=policy.workload,
            workload_payload=workload_payload,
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
            qualification_sha256="",
            limitations=[msg],
        )

    n_pairs = max(1, int(pairs))
    per_thread_cpu_med: Dict[int, float] = {}
    primary_samples: List[Dict[str, float]] = []
    primary_counters: Dict[str, float] = {}
    primary_work: Dict[str, int] = {}
    primary_cfg: Dict[str, Any] = {}
    checks: List[CheckResult] = []
    limitations: List[str] = []
    if allow_local and not is_dedicated:
        limitations.append("Measured with --allow-local on a non-dedicated workstation (treat wall-clock CIs as advisory).")

    for t_cnt in thread_list:
        rng = np.random.default_rng(707)
        t_load0 = time.perf_counter()
        try:
            if resolved_prof is not None:
                open_prof = getattr(spec, "open_profile_benchmark", None)
                if not callable(open_prof):
                    raise MissingArtifactError(f"Adapter '{spec.name}' does not implement open_profile_benchmark for profile '{profile_name}'")
                bench = open_prof(resolved_prof, target, rng, threads=t_cnt)
            else:
                bench = _open_bench_with_threads(spec, policy.workload, target, rng, threads=t_cnt, size=size)
        except MissingArtifactError as exc:
            chk = CheckResult("native_artifact", "MISSING_EVIDENCE", str(exc))
            return build_performance_profile(
                framework=spec.name,
                tier=tier,
                mode="measured",
                workload=policy.workload,
                workload_payload=workload_payload,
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
        load_s = time.perf_counter() - t_load0

        try:
            # Cold compile / first call
            t_comp0 = time.perf_counter()
            r0 = bench.run()
            bench.synchronize(r0)
            compile_s = time.perf_counter() - t_comp0

            sig_warm = bench.signature()
            c_before = dict(bench.counters())
            w_before = dict(bench.work())

            samples: List[Dict[str, float]] = []
            new_sigs = 0
            dev_mem_missing = False
            for idx in range(n_pairs):
                c0 = _cpu_seconds_total()
                t0 = time.perf_counter()
                rs = bench.run()
                bench.synchronize(rs)
                dt = max(time.perf_counter() - t0, 1e-12)
                dc = max(_cpu_seconds_total() - c0, 0.0)
                if bench.signature() != sig_warm:
                    new_sigs += 1
                sample: Dict[str, float] = {
                    "pair": float(idx),
                    "threads": float(t_cnt),
                    "wall_s_per_unit": float(dt),
                    "cpu_s_per_unit": float(dc),
                    "peak_rss_bytes": float(_peak_rss_bytes()),
                }
                dev_b = _peak_device_bytes(target)
                if dev_b is None:
                    dev_mem_missing = True
                elif dev_b > 0:
                    sample["peak_device_bytes"] = float(dev_b)
                samples.append(sample)
            if dev_mem_missing and target.platform != "cpu":
                checks.append(
                    CheckResult(
                        "device_memory_probe",
                        "MISSING_EVIDENCE",
                        f"Accelerator memory_stats() unavailable on target '{target.name}'",
                    )
                )

            c_after = dict(bench.counters())
            w_after = dict(bench.work())
            eff_cfg = dict(bench.effective_config())

            steady_counters: Dict[str, float] = dict(c_after)
            steady_counters["steady.new_signatures"] = float(new_sigs)
            if "shape_growths_total" in c_after and "shape_growths_total" in c_before:
                steady_counters["steady.shape_growths"] = float(
                    c_after["shape_growths_total"] - c_before["shape_growths_total"]
                )
            else:
                steady_counters.setdefault("steady.shape_growths", 0.0)
            if "dispatches_total" in c_after and "dispatches_total" in c_before:
                steady_counters["dispatches.per_call"] = float(
                    c_after["dispatches_total"] - c_before["dispatches_total"]
                ) / float(n_pairs)
            steady_counters["load_s"] = float(load_s)
            steady_counters["compile_s"] = float(compile_s)
            steady_counters["wall_s_per_unit_median"] = float(np.median([s["wall_s_per_unit"] for s in samples]))
            steady_counters["cpu_s_per_unit_median"] = float(np.median([s["cpu_s_per_unit"] for s in samples]))
            steady_counters["peak_rss_bytes"] = float(max(s["peak_rss_bytes"] for s in samples))
            if any("peak_device_bytes" in s for s in samples):
                steady_counters["peak_device_bytes"] = float(max(s.get("peak_device_bytes", 0.0) for s in samples))

            per_thread_cpu_med[t_cnt] = steady_counters["cpu_s_per_unit_median"]

            if t_cnt == primary_threads:
                primary_samples = samples
                primary_counters = steady_counters
                work_delta = {k: int(w_after.get(k, 0) - w_before.get(k, 0)) for k in set(w_after) | set(w_before)}
                if not work_delta or all(v == 0 for v in work_delta.values()):
                    work_delta = dict(w_after) or {"units": n_pairs}
                primary_work = work_delta
                primary_cfg = eff_cfg
        finally:
            bench.close()

    # Optional 3-size empirical complexity sweep
    exps: Dict[str, float] = {}
    sweep_fn = getattr(spec, "complexity_sweep", None)
    if callable(sweep_fn):
        exps.update(sweep_fn(target))

    checks.append(evaluate_structural_contract(primary_counters, policy, exps))

    # CPU work amplification check when a thread sweep (e.g. 1, 4) was requested
    if len(thread_list) >= 2:
        t_lo, t_hi = min(thread_list), max(thread_list)
        c_lo = max(per_thread_cpu_med.get(t_lo, 0.0), 1e-12)
        c_hi = per_thread_cpu_med.get(t_hi, 0.0)
        amp = float(c_hi / c_lo)
        primary_counters["cpu_work_amp"] = amp
        if amp > policy.max_cpu_work_amp:
            checks.append(
                CheckResult(
                    "cpu_work_amplification",
                    "FAIL",
                    f"CPU-s amplification A({t_hi}/{t_lo})={amp:.2f}x > max {policy.max_cpu_work_amp:.2f}x",
                    {"t_lo": t_lo, "t_hi": t_hi, "cpu_s_lo": c_lo, "cpu_s_hi": c_hi, "cpu_work_amp": amp},
                )
            )
        else:
            checks.append(
                CheckResult(
                    "cpu_work_amplification",
                    "PASS",
                    f"CPU-s amplification A({t_hi}/{t_lo})={amp:.2f}x <= max {policy.max_cpu_work_amp:.2f}x",
                    {"t_lo": t_lo, "t_hi": t_hi, "cpu_s_lo": c_lo, "cpu_s_hi": c_hi, "cpu_work_amp": amp},
                )
            )

    if n_pairs < policy.min_pairs:
        checks.append(
            CheckResult(
                "sample_count",
                "INCONCLUSIVE",
                f"Collected {n_pairs} paired samples < policy min_pairs={policy.min_pairs}",
                {"pairs": n_pairs, "min_pairs": policy.min_pairs},
            )
        )

    return build_performance_profile(
        framework=spec.name,
        tier=tier,
        mode="measured",
        workload=workload_label,
        workload_payload=workload_payload,
        implementation=f"{spec.name}-verus",
        target=target.name,
        factors=factors,
        hardware=hw,
        config=primary_cfg,
        work=primary_work,
        counters=primary_counters,
        samples=primary_samples,
        checks=checks,
        policy=policy,
        qualification_sha256=qualification_sha256,
        limitations=limitations,
        cold={
            "load_s": float(primary_counters.get("load_s", 0.0)),
            "compile_s": float(primary_counters.get("compile_s", 0.0)),
        },
    )
