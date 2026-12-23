"""Full-executable hardware memory, constant-bloat, and lifecycle qualification."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Tuple

from .contracts import CheckResult, Contract, System, Target


def detect_hardware_fingerprint() -> Dict[str, Any]:
    """Record exact host/device hardware and JAX/NumPy toolchain versions."""
    import platform as _plat
    import sys

    import numpy as np

    info: Dict[str, Any] = {
        "os": _plat.system(),
        "machine": _plat.machine(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "jax_platform": "none",
        "devices": [],
    }
    try:
        import jax

        devs = list(jax.local_devices())
        info["jax"] = jax.__version__
        info["jax_platform"] = devs[0].platform if devs else "none"
        dev_list = []
        for d in devs:
            entry: Dict[str, Any] = {"id": int(d.id), "platform": str(d.platform), "kind": str(getattr(d, "device_kind", d.platform))}
            try:
                ms = d.memory_stats()
                if ms:
                    entry["bytes_limit"] = int(ms.get("bytes_limit", 0))
            except Exception:
                pass
            dev_list.append(entry)
        info["devices"] = dev_list
    except Exception:
        pass
    return info


def target_matches_runtime(target: Target, hw: Mapping[str, Any]) -> Tuple[bool, str]:
    """Enforce named hardware matching: unavailable GPU targets return MISSING_EVIDENCE, never PASS."""
    plat = str(hw.get("jax_platform", "cpu"))
    if target.platform == "cpu":
        return True, "cpu"
    if plat != "gpu":
        return False, f"Requested GPU target '{target.name}' but active platform is '{plat}'"
    devs = hw.get("devices", [])
    kind = " ".join(str(d.get("kind", "")) for d in devs).lower()
    if target.name.lower() not in ("gpu", "cuda") and target.name.lower() not in kind:
        return False, f"Requested GPU '{target.name}' but active device is '{kind}'"
    return True, kind


def qualify_full_executables(
    sys_obj: System,
    contract: Contract,
    target: Target,
) -> CheckResult:
    """Inspect compiled ``memory_analysis()``, HLO constants, and live peak device memory on actual executables."""
    hw = detect_hardware_fingerprint()
    ok_hw, hw_msg = target_matches_runtime(target, hw)
    if not ok_hw:
        return CheckResult("hardware_executables", "MISSING_EVIDENCE", hw_msg, {"hardware": hw})

    execs = dict(sys_obj.executables())
    if not execs:
        eff_cfg = dict(sys_obj.effective_config())
        if contract.requires_jax_executables and eff_cfg.get("jit", True) is not False:
            return CheckResult(
                "hardware_executables",
                "MISSING_EVIDENCE",
                "Framework contract requires JAX executables, but adapter returned none for this config",
                {"hardware": hw, "config": eff_cfg},
            )
        return CheckResult("hardware_executables", "PASS", "No JIT executables declared (native/eager config)", {"hardware": hw})

    import jax
    import numpy as np

    reports: Dict[str, Any] = {}
    failures: List[str] = []

    for name, (fn, sample_args) in execs.items():
        # 1. Check closed-over constants via make_jaxpr when fn is a plain callable or wrapped jitted fn
        try:
            closed = jax.make_jaxpr(fn)(*sample_args)
            const_bytes = sum(int(np.asarray(c).nbytes) for c in closed.consts)
        except Exception:
            const_bytes = 0

        compiled = jax.jit(fn).lower(*sample_args).compile()
        ma = compiled.memory_analysis()
        arg_b = int(ma.argument_size_in_bytes)
        temp_b = int(ma.temp_size_in_bytes)
        out_b = int(ma.output_size_in_bytes)
        alias_b = int(ma.alias_size_in_bytes)

        flops = 0.0
        bytes_acc = 0.0
        try:
            ca = compiled.cost_analysis()
            if isinstance(ca, list) and ca:
                ca = ca[0]
            if isinstance(ca, dict):
                flops = float(ca.get("flops", 0.0))
                bytes_acc = float(ca.get("bytes accessed", 0.0))
        except Exception:
            pass

        # Execute once to measure live runtime peak memory
        res = compiled(*sample_args)
        jax.block_until_ready(res)

        peak_live = 0
        limit_b = 0
        devs = jax.local_devices()
        if devs:
            try:
                ms = devs[0].memory_stats()
                if ms:
                    peak_live = int(ms.get("peak_bytes_in_use", 0))
                    limit_b = int(ms.get("bytes_limit", 0))
            except Exception:
                pass

        reports[name] = {
            "const_bytes": const_bytes,
            "argument_bytes": arg_b,
            "temp_bytes": temp_b,
            "output_bytes": out_b,
            "alias_bytes": alias_b,
            "flops": flops,
            "bytes_accessed": bytes_acc,
            "peak_live_bytes": peak_live,
            "device_limit_bytes": limit_b,
        }

        if const_bytes > contract.max_const_bytes:
            failures.append(f"{name}: closed-over constants {const_bytes} B > {contract.max_const_bytes} B")
        # For large tables (> 16 MiB), guard against full-table hidden copies (e.g. XLA TransposeHoisting)
        if arg_b >= 16 * 1024 * 1024 and temp_b > int(contract.max_temp_fraction_of_args * arg_b):
            failures.append(
                f"{name}: temp={temp_b / 1024**2:.1f} MiB exceeds {contract.max_temp_fraction_of_args:.0%} of args={arg_b / 1024**2:.1f} MiB"
            )
        if limit_b > 0 and peak_live > int(0.95 * limit_b):
            failures.append(f"{name}: peak_live={peak_live / 1024**3:.2f} GiB > 95% of limit={limit_b / 1024**3:.2f} GiB")

    if failures:
        return CheckResult("hardware_executables", "FAIL", "; ".join(failures), {"executables": reports, "hardware": hw})
    return CheckResult(
        "hardware_executables",
        "PASS",
        f"Qualified {len(reports)} full production executable(s) on {hw_msg}",
        {"executables": reports, "hardware": hw},
    )
