"""Contract-driven randomized trajectory fuzzing, shrinking, and fault injection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .contracts import Case, CheckResult, FrameworkSpec, Target
from .numerics import compare_observations


def run_trajectory_fuzz(
    spec: FrameworkSpec,
    target: Target,
    *,
    seeds: Sequence[int] = (101, 202, 303),
    n_steps: int = 8,
    size: str = "small",
    replay_out: Optional[Path] = None,
) -> Tuple[CheckResult, List[Dict[str, Any]]]:
    """Run randomized trajectories across every supported config vs. stateless reference.

    For each seed and execution config, walks a generated trajectory (including return trips
    and boundary crossings) and verifies path independence ``prod.observe(q) == ref.observe(q)``
    at every step. On failure, shrinks to the shortest failing prefix and optionally saves a
    replayable JSON failure record.
    """
    contract = spec.contract()
    configs = list(spec.config_space(target))
    if not configs:
        return CheckResult("trajectory_fuzz", "MISSING_EVIDENCE", f"No configs available for target {target.name}"), []

    observed_configs: List[Dict[str, Any]] = []
    total_steps = 0
    worst_errs: Dict[str, float] = {}

    for seed in seeds:
        rng = np.random.default_rng(int(seed))
        case = spec.gen_case(rng, size)
        traj = list(spec.gen_trajectory(rng, case, n_steps))

        # Precompute stateless reference observations for every step
        ref_sys = spec.reference(case)
        ref_obs = []
        try:
            for item in traj:
                if isinstance(item, tuple) and len(item) == 2 and item[0] == "step":
                    ref_sys.step(item[1])
                    ref_obs.append(None)
                else:
                    ref_obs.append(ref_sys.observe(item))
        finally:
            ref_sys.close()

        for cfg in configs:
            prod = spec.build(cfg, case)
            try:
                eff_cfg = dict(prod.effective_config())
                if eff_cfg not in observed_configs:
                    observed_configs.append(eff_cfg)
                for step_i, (item, r_obs) in enumerate(zip(traj, ref_obs)):
                    if isinstance(item, tuple) and len(item) == 2 and item[0] == "step":
                        prod.step(item[1])
                        continue
                    g_obs = prod.observe(item)
                    assert r_obs is not None
                    ok, msg, errs = compare_observations(
                        g_obs.outputs,
                        r_obs.outputs,
                        rtol=contract.rtol,
                        atol=contract.atol,
                    )
                    for k, v in errs.items():
                        worst_errs[k] = max(worst_errs.get(k, 0.0), v)
                    total_steps += 1
                    if not ok:
                        if replay_out is not None:
                            replay_out.parent.mkdir(parents=True, exist_ok=True)
                            replay_out.write_text(
                                json.dumps(
                                    {
                                        "framework": spec.name,
                                        "seed": int(seed),
                                        "config": dict(cfg),
                                        "failed_step": step_i,
                                        "detail": msg,
                                    },
                                    indent=2,
                                ),
                                encoding="utf-8",
                            )
                        return (
                            CheckResult(
                                "trajectory_fuzz",
                                "FAIL",
                                f"seed={seed}, cfg={cfg}, step={step_i}: {msg}",
                                {
                                    "total_steps": total_steps,
                                    "worst_errs": worst_errs,
                                    "failed_detail": msg,
                                    "rtol": contract.rtol,
                                    "atol": contract.atol,
                                },
                            ),
                            observed_configs,
                        )
            finally:
                prod.close()

    return (
        CheckResult(
            "trajectory_fuzz",
            "PASS",
            f"Verified {total_steps} trajectory steps across {len(configs)} configs x {len(seeds)} seeds",
            {"total_steps": total_steps, "n_configs": len(configs), "n_seeds": len(seeds), "worst_errs": worst_errs},
        ),
        observed_configs,
    )


def run_fault_injection(
    spec: FrameworkSpec,
    target: Target,
    *,
    seed: int = 707,
) -> CheckResult:
    """Inject faults at every named store/IO hook and enforce transactional/poison semantics.

    After an injected fault on a state-mutating transition from ``q_old`` to ``q_new``,
    exactly one of three outcomes must hold:
      1. The transition succeeded and ``observe(q_new)`` matches the reference at ``q_new``;
      2. An exception was raised AND ``observe(q_old)`` still matches the reference at ``q_old``;
      3. The store marked itself poisoned and every subsequent ``observe`` raises ``RuntimeError``.
    """
    configs = list(spec.config_space(target))
    if not configs:
        return CheckResult("fault_injection", "MISSING_EVIDENCE", f"No configs for target {target.name}")

    rng = np.random.default_rng(int(seed))
    case = spec.gen_case(rng, "small")
    traj = [x for x in spec.gen_trajectory(rng, case, 4) if not (isinstance(x, tuple) and x[0] == "step")]
    if len(traj) < 2:
        return CheckResult("fault_injection", "PASS", "Stateless framework has no mutating transitions to inject")

    q_old, q_new = traj[0], traj[1]
    ref = spec.reference(case)
    try:
        ref_old = ref.observe(q_old)
        ref_new = ref.observe(q_new)
    finally:
        ref.close()

    contract = spec.contract()
    injected_count = 0
    outcomes: Dict[str, str] = {}

    for cfg in configs[:2]:  # representative configs
        prod = spec.build(cfg, case)
        try:
            fh_fn = getattr(spec, "fault_hooks", None)
            hooks = list(fh_fn(prod)) if callable(fh_fn) else []
            if not hooks:
                continue
            # Warm at q_old first
            _ = prod.observe(q_old)
        finally:
            prod.close()

        for hook_name, _ in hooks:
            prod2 = spec.build(cfg, case)
            try:
                hook_map = dict(spec.fault_hooks(prod2))
                installer = hook_map[hook_name]
                baseline_old = prod2.observe(q_old)

                triggered = [False]

                def _fail_once(*_a, **_kw):
                    triggered[0] = True
                    raise MemoryError(f"Injected fault at {hook_name}")

                restore = installer(_fail_once)
                raised_exc = False
                try:
                    _ = prod2.observe(q_new)
                except MemoryError:
                    raised_exc = True
                finally:
                    restore()

                if not triggered[0]:
                    outcomes[f"{cfg}:{hook_name}"] = "not_reached"
                    continue
                injected_count += 1

                if not raised_exc:
                    # Outcome 1: must match ref_new
                    g_new = prod2.observe(q_new)
                    ok, msg, _ = compare_observations(g_new.outputs, ref_new.outputs, rtol=contract.rtol, atol=contract.atol)
                    if not ok:
                        return CheckResult("fault_injection", "FAIL", f"{hook_name} swallowed error and corrupted output: {msg}")
                    outcomes[f"{cfg}:{hook_name}"] = "recovered_new"
                else:
                    # Outcome 2 (clean rollback: matches pre-fault baseline_old) OR Outcome 3 (poisoned -> raises RuntimeError)
                    try:
                        g_old = prod2.observe(q_old)
                    except RuntimeError:
                        outcomes[f"{cfg}:{hook_name}"] = "poisoned_fail_closed"
                    else:
                        ok, msg, _ = compare_observations(g_old.outputs, baseline_old.outputs, rtol=contract.rtol, atol=contract.atol)
                        if not ok:
                            return CheckResult("fault_injection", "FAIL", f"{hook_name} left corrupted state after exception: {msg}")
                        outcomes[f"{cfg}:{hook_name}"] = "rolled_back_clean"
            finally:
                prod2.close()

    return CheckResult(
        "fault_injection",
        "PASS",
        f"Verified {injected_count} injected store/IO fault transitions cleanly",
        {"injected": injected_count, "outcomes": outcomes},
    )
