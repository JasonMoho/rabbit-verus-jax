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
    """Enforce named hardware matching across CPU, NVIDIA/AMD/Apple GPU, and TPU stacks."""
    plat = str(hw.get("jax_platform", "cpu")).lower()
    t_plat = str(target.platform).lower()
    t_name = str(target.name).strip().lower()
    devs = hw.get("devices", [])
    kind = " ".join(str(d.get("kind", "")) for d in devs).lower()
    is_metal = plat == "metal" or "metal" in kind or "apple" in kind
    is_rocm = plat == "rocm" or any(tok in kind for tok in ("rocm", "amd", "instinct", "radeon", "mi2", "mi3"))
    is_cuda = (plat in ("gpu", "cuda")) and not is_metal and not is_rocm

    if t_plat == "cpu" or t_name == "cpu":
        if plat == "cpu":
            return True, "cpu"
        if plat == "none":
            return True, "cpu (native, no JAX)"
        return False, f"Requested CPU target '{target.name}' but active platform is '{plat}' ({kind})"
    if t_plat == "tpu" or t_name.startswith("tpu"):
        if plat != "tpu":
            return False, f"Requested TPU target '{target.name}' but active platform is '{plat}'"
        if t_name != "tpu" and t_name not in kind:
            return False, f"Requested TPU '{target.name}' but active devices are '{kind}'"
        return True, kind or plat
    if plat not in ("gpu", "cuda", "rocm", "metal"):
        return False, f"Requested accelerator target '{target.name}' but active platform is '{plat}'"
    if t_name in ("gpu", "accelerator"):
        return True, kind or plat
    if t_name == "cuda":
        if not is_cuda:
            return False, f"Requested CUDA target but active runtime is '{plat}' ({kind})"
        return True, kind or plat
    if t_name == "rocm":
        if not is_rocm:
            return False, f"Requested ROCm target but active runtime is '{plat}' ({kind})"
        return True, kind or plat
    if t_name in ("metal", "mps"):
        if not is_metal:
            return False, f"Requested Metal target but active runtime is '{plat}' ({kind})"
        return True, kind or plat
    if t_name not in kind:
        return False, f"Requested device '{target.name}' but active device is '{kind or plat}'"
    return True, kind or plat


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

        peak_live: Optional[int] = None
        limit_b: Optional[int] = None
        devs = jax.local_devices()
        if devs:
            try:
                ms = devs[0].memory_stats()
                if ms and "peak_bytes_in_use" in ms:
                    peak_live = int(ms["peak_bytes_in_use"])
                if ms and "bytes_limit" in ms:
                    limit_b = int(ms["bytes_limit"])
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
        if target.platform != "cpu" and (peak_live is None or limit_b is None or limit_b <= 0):
            return CheckResult(
                "hardware_executables",
                "MISSING_EVIDENCE",
                f"{name}: device memory_stats() unavailable on {hw_msg} (cannot verify VRAM ceiling)",
                {"executables": reports, "hardware": hw},
            )
        if limit_b is not None and limit_b > 0 and peak_live is not None and peak_live > int(0.95 * limit_b):
            failures.append(f"{name}: peak_live={peak_live / 1024**3:.2f} GiB > 95% of limit={limit_b / 1024**3:.2f} GiB")

    if failures:
        return CheckResult("hardware_executables", "FAIL", "; ".join(failures), {"executables": reports, "hardware": hw})
    return CheckResult(
        "hardware_executables",
        "PASS",
        f"Qualified {len(reports)} full production executable(s) on {hw_msg}",
        {"executables": reports, "hardware": hw},
    )
