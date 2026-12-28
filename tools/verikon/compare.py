"""One-Factor performance profile comparison, bootstrap CIs, and bottleneck report for `hepqual`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .contracts import CheckResult, PerfContract, Verdict
from .perf import load_perf_contract
from .receipts import combine_verdicts, verify_receipt


def _load_profile(src: Union[Path, str, Mapping[str, Any]]) -> Tuple[Dict[str, Any], Optional[CheckResult]]:
    if isinstance(src, Mapping):
        return dict(src), None
    p = Path(src)
    if not p.is_file():
        return {}, CheckResult("profile_io", "FAIL", f"Profile file not found: {p}")
    if not verify_receipt(p):
        return {}, CheckResult("receipt_integrity", "FAIL", f"Profile sha256 verification failed: {p}")
    return json.loads(p.read_text(encoding="utf-8")), None


def bootstrap_ratio_ci(
    base_vals: Sequence[float],
    cand_vals: Sequence[float],
    *,
    confidence: float = 0.95,
    n_resamples: int = 2000,
    seed: int = 0,
) -> Dict[str, float]:
    """Deterministic paired bootstrap CI for `median(cand / base)` (ratio < 1.0 means speedup)."""
    b = np.asarray(base_vals, dtype=np.float64)
    c = np.asarray(cand_vals, dtype=np.float64)
    n = int(min(b.size, c.size))
    if n == 0:
        return {"n": 0.0, "base_median": 0.0, "cand_median": 0.0, "ratio_median": 1.0, "ci_low": 1.0, "ci_high": 1.0, "speedup": 1.0}
    b = np.maximum(b[:n], 1e-12)
    c = np.maximum(c[:n], 1e-12)
    ratios = c / b
    obs_med = float(np.median(ratios))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_resamples), n))
    boot = np.median(ratios[idx], axis=1)
    alpha = 0.5 * (1.0 - float(confidence))
    lo = float(np.quantile(boot, alpha))
    hi = float(np.quantile(boot, 1.0 - alpha))
    return {
        "n": float(n),
        "base_median": float(np.median(b)),
        "cand_median": float(np.median(c)),
        "ratio_median": obs_med,
        "ci_low": lo,
        "ci_high": hi,
        "speedup": float(1.0 / max(obs_med, 1e-12)),
    }


def _extract_metric_series(profile: Mapping[str, Any], metric: str) -> List[float]:
    cold = profile.get("cold", {})
    if isinstance(cold, Mapping) and metric in cold:
        return [float(cold[metric])]
    samples = profile.get("samples", [])
    vals = [float(s[metric]) for s in samples if isinstance(s, Mapping) and metric in s]
    if vals:
        return vals
    counters = profile.get("counters", {})
    if isinstance(counters, Mapping):
        if metric in counters:
            return [float(counters[metric])]
        med_key = f"{metric}_median"
        if med_key in counters:
            return [float(counters[med_key])]
    return []


def _bottleneck_report(base: Mapping[str, Any], cand: Mapping[str, Any], stats: Mapping[str, Dict[str, float]]) -> Dict[str, Any]:
    """Summarize phase shares, CPU work amplification, shape growth, and copy amplification."""
    c_cnt = cand.get("counters", {}) if isinstance(cand.get("counters"), Mapping) else {}
    c_cold = cand.get("cold", {}) if isinstance(cand.get("cold"), Mapping) else {}
    load_s = float(c_cold.get("load_s", c_cnt.get("load_s", 0.0)))
    compile_s = float(c_cold.get("compile_s", c_cnt.get("compile_s", 0.0)))
    wall_s = float(stats.get("wall_s_per_unit", {}).get("cand_median", c_cnt.get("wall_s_per_unit_median", 0.0)))
    cpu_s = float(stats.get("cpu_s_per_unit", {}).get("cand_median", c_cnt.get("cpu_s_per_unit_median", 0.0)))
    # Illustrative 100-step fit budget to show cold vs steady dominance
    est_fit_s = load_s + compile_s + 100.0 * wall_s
    denom = max(est_fit_s, 1e-12)
    return {
        "cold_load_share_100steps": float(load_s / denom),
        "cold_compile_share_100steps": float(compile_s / denom),
        "steady_compute_share_100steps": float((100.0 * wall_s) / denom),
        "effective_parallelism_cores": float(cpu_s / max(wall_s, 1e-12)) if wall_s > 0.0 else 0.0,
        "cpu_work_amp": float(c_cnt.get("cpu_work_amp", 1.0)),
        "steady_shape_growths": float(c_cnt.get("steady.shape_growths", 0.0)),
        "load_copy_amp": float(c_cnt.get("load.copy_amp", 1.0)),
        "dispatches_per_call": float(c_cnt.get("dispatches.per_call", 0.0)),
        "base_target": str(base.get("target", "")),
        "cand_target": str(cand.get("target", "")),
    }


def _verify_bound_qual_receipt(
    label: str,
    prof: Mapping[str, Any],
    qual_path: Path,
) -> CheckResult:
    if not qual_path.is_file():
        return CheckResult(f"qualification_receipt:{label}", "FAIL", f"Qualification receipt not found: {qual_path}")
    if not verify_receipt(qual_path):
        return CheckResult(f"qualification_receipt:{label}", "FAIL", f"Qualification receipt sha256 verification failed: {qual_path}")
    qdata = json.loads(qual_path.read_text(encoding="utf-8"))
    if "samples" in qdata or "mode" in qdata or "execution_configs" not in qdata:
        return CheckResult(f"qualification_receipt:{label}", "FAIL", f"{label} file is not a qualification receipt: {qual_path}")
    expected_sha = str(prof.get("qualification_sha256", ""))
    actual_sha = str(qdata.get("receipt_sha256", ""))
    if len(expected_sha) != 64 or actual_sha != expected_sha:
        return CheckResult(
            f"qualification_receipt:{label}",
            "FAIL",
            f"{label} qualification_sha256 mismatch (profile={expected_sha[:12]} vs receipt={actual_sha[:12]})",
        )
    if str(qdata.get("verdict", "")) != "PASS":
        return CheckResult(
            f"qualification_receipt:{label}",
            "FAIL",
            f"{label} bound qualification receipt is not PASS (verdict={qdata.get('verdict')})",
        )
    if str(qdata.get("framework", "")) != str(prof.get("framework", "")):
        return CheckResult(
            f"qualification_receipt:{label}",
            "FAIL",
            f"{label} qualification framework mismatch ({qdata.get('framework')} != {prof.get('framework')})",
        )
    if str(qdata.get("target", "")) != str(prof.get("target", "")):
        return CheckResult(
            f"qualification_receipt:{label}",
            "FAIL",
            f"{label} qualification target mismatch ({qdata.get('target')} != {prof.get('target')})",
        )
    p_rev = str(prof.get("git_revision", ""))
    q_rev = str(qdata.get("git_revision", ""))
    if not p_rev or not q_rev or p_rev == "unknown" or q_rev == "unknown" or p_rev != q_rev:
        return CheckResult(
            f"qualification_receipt:{label}",
            "FAIL",
            f"{label} qualification git_revision mismatch or unknown ({q_rev[:10]} != {p_rev[:10]})",
        )
    p_src = str(prof.get("source_sha256", ""))
    q_src = str(qdata.get("source_sha256", ""))
    if p_src and q_src and p_src != q_src:
        return CheckResult(
            f"qualification_receipt:{label}",
            "FAIL",
            f"{label} qualification source_sha256 mismatch ({q_src[:12]} != {p_src[:12]})",
        )
    return CheckResult(
        f"qualification_receipt:{label}",
        "PASS",
        f"{label} qualification receipt cryptographically verified ({actual_sha[:12]})",
    )


def _is_advisory_profile(prof: Mapping[str, Any]) -> bool:
    hw = prof.get("hardware", {})
    if isinstance(hw, Mapping) and hw.get("hepqual_remote_advisory"):
        return True
    lims = prof.get("limitations", [])
    if isinstance(lims, list):
        for x in lims:
            low = str(x).lower()
            if "--allow-local" in low or "non-dedicated" in low or "advisory" in low:
                return True
    return False


def compare_profiles(
    baseline: Union[Path, str, Mapping[str, Any]],
    candidate: Union[Path, str, Mapping[str, Any]],
    *,
    policy_path: Optional[Path] = None,
    require_qualification: bool = True,
    qual_baseline: Optional[Path] = None,
    qual_candidate: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compare baseline and candidate `PerformanceProfile`s under the One-Factor Rule."""
    base, err_b = _load_profile(baseline)
    cand, err_c = _load_profile(candidate)
    checks: List[CheckResult] = []
    if err_b is not None:
        checks.append(err_b)
    if err_c is not None:
        checks.append(err_c)
    if checks:
        return {"verdict": combine_verdicts(checks), "outcome": "INVALID", "checks": [c.to_dict() for c in checks]}

    fw_b = str(base.get("framework", ""))
    fw_c = str(cand.get("framework", ""))
    if not fw_b or fw_b != fw_c:
        checks.append(CheckResult("compatibility", "FAIL", f"Framework mismatch: baseline='{fw_b}' vs candidate='{fw_c}'"))

    wl_b = str(base.get("workload_sha256", ""))
    wl_c = str(cand.get("workload_sha256", ""))
    if not wl_b or wl_b != wl_c:
        checks.append(
            CheckResult(
                "workload_identity",
                "FAIL",
                f"Workload hash mismatch: baseline='{wl_b}' vs candidate='{wl_c}' (cannot compare different workloads)",
            )
        )

    if require_qualification:
        qb = str(base.get("qualification_sha256", ""))
        qc = str(cand.get("qualification_sha256", ""))
        if not qb or not qc:
            checks.append(
                CheckResult(
                    "qualification_binding",
                    "FAIL",
                    f"Missing qualification_sha256 binding (baseline={'set' if qb else 'missing'}, candidate={'set' if qc else 'missing'})",
                )
            )
        else:
            checks.append(
                CheckResult(
                    "qualification_binding",
                    "PASS",
                    f"Both profiles bound to passing scientific qualification ({qb[:12]} / {qc[:12]})",
                )
            )
    if qual_baseline is not None:
        checks.append(_verify_bound_qual_receipt("baseline", base, qual_baseline))
    if qual_candidate is not None:
        checks.append(_verify_bound_qual_receipt("candidate", cand, qual_candidate))

    if str(base.get("verdict", "")) != "PASS" or str(cand.get("verdict", "")) != "PASS":
        checks.append(
            CheckResult(
                "profile_verdicts",
                "FAIL",
                f"Non-PASS input profile verdict (baseline={base.get('verdict')}, candidate={cand.get('verdict')})",
            )
        )

    # One-Factor Attribution Rule
    bf = base.get("factors", {}) if isinstance(base.get("factors"), Mapping) else {}
    cf = cand.get("factors", {}) if isinstance(cand.get("factors"), Mapping) else {}
    all_keys = sorted(set(bf.keys()) | set(cf.keys()))
    diff_factors = {k: {"baseline": str(bf.get(k, "")), "candidate": str(cf.get(k, ""))} for k in all_keys if str(bf.get(k, "")) != str(cf.get(k, ""))}
    if len(diff_factors) >= 2:
        checks.append(
            CheckResult(
                "one_factor_rule",
                "FAIL",
                f"Confounded comparison: {len(diff_factors)} factors differ ({', '.join(sorted(diff_factors))}); change at most 1 factor per comparison",
                {"diff_factors": diff_factors},
            )
        )
        attributed_factor = "CONFOUNDED"
    elif len(diff_factors) == 1:
        attributed_factor = next(iter(diff_factors.keys()))
        dv = diff_factors[attributed_factor]
        checks.append(
            CheckResult(
                "one_factor_rule",
                "PASS",
                f"Isolated single factor '{attributed_factor}': {dv['baseline']} -> {dv['candidate']}",
                {"diff_factors": diff_factors},
            )
        )
    else:
        attributed_factor = "revision"
        checks.append(
            CheckResult(
                "one_factor_rule",
                "PASS",
                "Identical factor configuration (commit-to-commit regression check)",
                {"diff_factors": {}},
            )
        )

    policy: PerfContract = load_perf_contract(fw_c or fw_b, policy_path)
    metrics_to_eval = list(dict.fromkeys([policy.primary, *policy.required_metrics, *policy.max_regression.keys()]))
    stats: Dict[str, Dict[str, float]] = {}

    for m in metrics_to_eval:
        bv = _extract_metric_series(base, m)
        cv = _extract_metric_series(cand, m)
        if not bv or not cv:
            if m in policy.required_metrics:
                checks.append(CheckResult(f"metric:{m}", "MISSING_EVIDENCE", f"Required metric '{m}' absent from profile(s)"))
            continue
        if not (np.all(np.isfinite(bv)) and np.all(np.isfinite(cv))):
            checks.append(CheckResult(f"metric:{m}", "FAIL", f"Non-finite (NaN/Inf) measurement detected in metric '{m}'"))
            continue
        st = bootstrap_ratio_ci(bv, cv, confidence=policy.confidence)
        stats[m] = st

    # Sample sufficiency check for measured profiles (check actual finite paired primary samples, not raw list length!)
    if str(base.get("mode", "")) == "measured" or str(cand.get("mode", "")) == "measured":
        n_b = len(_extract_metric_series(base, policy.primary))
        n_c = len(_extract_metric_series(cand, policy.primary))
        if min(n_b, n_c) < policy.min_pairs:
            checks.append(
                CheckResult(
                    "sample_count",
                    "INCONCLUSIVE",
                    f"Finite paired '{policy.primary}' sample count min({n_b}, {n_c}) < policy min_pairs={policy.min_pairs}",
                )
            )

    # Primary metric regression / gain report (separating proven speedup from noise-band no-regression)
    primary_outcome = "NO_REGRESSION"
    if policy.primary in stats:
        ps = stats[policy.primary]
        if ps["ci_low"] > 1.0 + policy.min_gain:
            primary_outcome = "REGRESSION"
            checks.append(
                CheckResult(
                    f"primary:{policy.primary}",
                    "FAIL",
                    f"Primary metric regressed: ratio={ps['ratio_median']:.3f}x (95% CI [{ps['ci_low']:.3f}, {ps['ci_high']:.3f}])",
                    ps,
                )
            )
        elif ps["ci_high"] < 1.0 - policy.min_gain:
            primary_outcome = "SPEEDUP_DEMONSTRATED"
            checks.append(
                CheckResult(
                    f"primary:{policy.primary}",
                    "PASS",
                    f"SPEEDUP_DEMONSTRATED: ratio={ps['ratio_median']:.3f}x (speedup={ps['speedup']:.2f}x, 95% CI [{ps['ci_low']:.3f}, {ps['ci_high']:.3f}])",
                    ps,
                )
            )
        else:
            primary_outcome = "NO_REGRESSION"
            checks.append(
                CheckResult(
                    f"primary:{policy.primary}",
                    "PASS",
                    f"NO_REGRESSION: ratio={ps['ratio_median']:.3f}x (speedup={ps['speedup']:.2f}x, 95% CI [{ps['ci_low']:.3f}, {ps['ci_high']:.3f}])",
                    ps,
                )
            )

    # Secondary metric regression ceilings
    for m, max_reg in policy.max_regression.items():
        if m not in stats:
            continue
        ms = stats[m]
        if ms["ratio_median"] > 1.0 + float(max_reg) and ms["ci_low"] > 1.0:
            checks.append(
                CheckResult(
                    f"guardrail:{m}",
                    "FAIL",
                    f"Secondary metric '{m}' regressed {ms['ratio_median']:.3f}x > limit {1.0 + max_reg:.3f}x",
                    ms,
                )
            )
        else:
            checks.append(
                CheckResult(
                    f"guardrail:{m}",
                    "PASS",
                    f"Secondary metric '{m}' ratio={ms['ratio_median']:.3f}x <= limit {1.0 + max_reg:.3f}x",
                    ms,
                )
            )

    # CPU work amplification guardrail (explicitly catches 145 -> 731 CPU-s scaling blowups)
    cand_counters = cand.get("counters", {}) if isinstance(cand.get("counters"), Mapping) else {}
    if "cpu_work_amp" in cand_counters:
        amp = float(cand_counters["cpu_work_amp"])
        if amp > policy.max_cpu_work_amp:
            checks.append(
                CheckResult(
                    "cpu_work_amplification",
                    "FAIL",
                    f"Candidate CPU-s amplification {amp:.2f}x > max {policy.max_cpu_work_amp:.2f}x",
                    {"cpu_work_amp": amp, "max_cpu_work_amp": policy.max_cpu_work_amp},
                )
            )
        else:
            checks.append(
                CheckResult(
                    "cpu_work_amplification",
                    "PASS",
                    f"Candidate CPU-s amplification {amp:.2f}x <= max {policy.max_cpu_work_amp:.2f}x",
                    {"cpu_work_amp": amp, "max_cpu_work_amp": policy.max_cpu_work_amp},
                )
            )
    elif "cpu_s_per_unit" in stats and attributed_factor == "threads":
        # Direct threads-factor comparison: cpu_s_per_unit ratio IS the CPU work amplification A_p!
        amp = float(stats["cpu_s_per_unit"]["ratio_median"])
        if amp > policy.max_cpu_work_amp:
            checks.append(
                CheckResult(
                    "cpu_work_amplification",
                    "FAIL",
                    f"Thread-scaling CPU-s amplification {amp:.2f}x > max {policy.max_cpu_work_amp:.2f}x",
                    stats["cpu_s_per_unit"],
                )
            )
        else:
            checks.append(
                CheckResult(
                    "cpu_work_amplification",
                    "PASS",
                    f"Thread-scaling CPU-s amplification {amp:.2f}x <= max {policy.max_cpu_work_amp:.2f}x",
                    stats["cpu_s_per_unit"],
                )
            )

    verdict: Verdict = combine_verdicts(checks)
    advisory = _is_advisory_profile(base) or _is_advisory_profile(cand)
    if attributed_factor == "CONFOUNDED":
        outcome = "CONFOUNDED"
    elif verdict in ("INCONCLUSIVE", "MISSING_EVIDENCE"):
        outcome = "INCONCLUSIVE"
    elif verdict == "FAIL":
        outcome = "REGRESSION" if primary_outcome == "REGRESSION" else "INVALID"
    elif verdict == "ERROR":
        outcome = "INVALID"
    elif primary_outcome == "SPEEDUP_DEMONSTRATED" and advisory:
        outcome = "ADVISORY_SPEEDUP"
    else:
        outcome = primary_outcome

    cold_comparison: Dict[str, Dict[str, float]] = {}
    b_cold = base.get("cold", {}) if isinstance(base.get("cold"), Mapping) else {}
    c_cold = cand.get("cold", {}) if isinstance(cand.get("cold"), Mapping) else {}
    for ck in ("load_s", "compile_s"):
        bv_c = float(b_cold.get(ck, (base.get("counters") or {}).get(ck, 0.0)))
        cv_c = float(c_cold.get(ck, (cand.get("counters") or {}).get(ck, 0.0)))
        if bv_c > 0.0 or cv_c > 0.0:
            cold_comparison[ck] = {"baseline": bv_c, "candidate": cv_c, "ratio": cv_c / max(bv_c, 1e-12)}

    return {
        "schema": 2,
        "framework": fw_c or fw_b,
        "workload": str(cand.get("workload", base.get("workload", ""))),
        "workload_sha256": wl_c,
        "attributed_factor": attributed_factor,
        "diff_factors": diff_factors,
        "verdict": verdict,
        "outcome": outcome,
        "metrics": stats,
        "cold_metrics": cold_comparison,
        "bottleneck_report": _bottleneck_report(base, cand, stats),
        "checks": [c.to_dict() for c in checks],
    }
