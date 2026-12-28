"""Environment, manifest, adapter, and freshness preflight (`hepqual doctor`).

Reuses the exact same manifest, adapter, policy, freshness, and hardware checks that
`hepqual check` enforces—so passing `doctor` guarantees no silent environment surprises.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .adapters import load_adapters_checked
from .config import ManifestError, load_local_config, load_manifest
from .contracts import CheckResult, Target
from .freshness import check_freshness
from .hardware import detect_hardware_fingerprint, target_matches_runtime
from .paths import repo_root
from .perf import load_perf_contract
from .receipts import combine_verdicts


def _discover_tool(name: str) -> Optional[str]:
    import os as _os

    hit = shutil.which(name)
    if hit:
        return hit
    if name == "cargo":
        c = Path.home() / ".cargo" / "bin" / "cargo"
        if c.is_file():
            return str(c)
    if name == "verus":
        env_v = _os.environ.get("VERUS_BIN", "").strip()
        cands = [Path(env_v)] if env_v else []
        cands.extend([
            Path.home() / ".local" / "verus" / "verus",
            Path.home() / "verus" / "verus",
            Path.home() / ".local" / "bin" / "verus",
            Path("/opt/verus/verus"),
        ])
        for cand in cands:
            if cand.is_file():
                return str(cand)
    return None


def run_doctor(
    framework: str = "all",
    *,
    target: Union[Target, str] = Target(name="cpu", platform="cpu"),
    repo: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run read-only preflight checks for the active repository and selected framework(s)."""
    if isinstance(target, str):
        low = target.strip().lower()
        plat = "cpu" if low == "cpu" else ("tpu" if low.startswith("tpu") else "gpu")
        target = Target(name=low, platform=plat)
    r = (repo or repo_root()).resolve()
    checks: List[CheckResult] = []
    fw_reports: Dict[str, Dict[str, Any]] = {}

    # 1. Strict manifest validation
    try:
        manifest = load_manifest(r, strict=True)
    except ManifestError as exc:
        checks.append(CheckResult("manifest", "ERROR", str(exc)))
        return {
            "schema": 1,
            "repo": str(r),
            "target": target.name,
            "verdict": "ERROR",
            "checks": [c.to_dict() for c in checks],
            "frameworks": fw_reports,
        }

    if manifest is None:
        checks.append(CheckResult("manifest", "MISSING_EVIDENCE", f"No hepqual.toml found under {r}"))
        return {
            "schema": 1,
            "repo": str(r),
            "target": target.name,
            "verdict": "MISSING_EVIDENCE",
            "checks": [c.to_dict() for c in checks],
            "frameworks": fw_reports,
        }
    checks.append(CheckResult("manifest", "PASS", f"Valid {manifest.source_file.name} ({len(manifest.frameworks)} framework(s))"))

    # 2. Local config (datasets & remotes) validation
    try:
        local_cfg = load_local_config(r)
        checks.append(
            CheckResult(
                "local_config",
                "PASS",
                f"Loaded {len(local_cfg.datasets)} dataset(s), {len(local_cfg.remotes)} remote(s)",
                {"sources": [str(p) for p in local_cfg.sources]},
            )
        )
    except ManifestError as exc:
        local_cfg = None
        checks.append(CheckResult("local_config", "ERROR", str(exc)))

    # 3. Hardware fingerprint & target match
    hw = detect_hardware_fingerprint()
    ok_hw, hw_msg = target_matches_runtime(target, hw)
    checks.append(
        CheckResult(
            "target_hardware",
            "PASS" if ok_hw else "MISSING_EVIDENCE",
            f"Active target '{hw_msg}' matches '{target.name}'" if ok_hw else hw_msg,
            {"hardware": hw},
        )
    )

    # 4. Adapter discovery (fail-closed)
    adapters, adapter_errors = load_adapters_checked(r)
    if framework == "all":
        selected = list(manifest.frameworks.keys())
    else:
        if framework not in manifest.frameworks:
            checks.append(
                CheckResult(
                    "framework_selection",
                    "ERROR",
                    f"Unknown framework '{framework}' (declared: {', '.join(sorted(manifest.frameworks))})",
                )
            )
            return {
                "schema": 1,
                "repo": str(r),
                "target": target.name,
                "verdict": "ERROR",
                "checks": [c.to_dict() for c in checks],
                "frameworks": fw_reports,
            }
        selected = [framework]

    for fw in selected:
        cfg = manifest.frameworks[fw]
        f_checks: List[CheckResult] = []
        fw_dir = cfg.root_dir(r)
        if not fw_dir.exists():
            f_checks.append(CheckResult(f"{fw}:path", "FAIL", f"Framework directory does not exist: {fw_dir}"))
        else:
            f_checks.append(CheckResult(f"{fw}:path", "PASS", str(fw_dir)))

        # Adapter check
        if fw in adapter_errors:
            f_checks.append(CheckResult(f"{fw}:adapter", "ERROR", adapter_errors[fw]))
        elif fw in adapters:
            f_checks.append(CheckResult(f"{fw}:adapter", "PASS", f"Loaded {type(adapters[fw]).__name__}"))
        else:
            f_checks.append(CheckResult(f"{fw}:adapter", "ERROR", f"No adapter loaded for '{fw}'"))

        # Policy check (fail-closed if declared)
        try:
            pol = load_perf_contract(fw, cfg.policy_path(r) if cfg.policy else None, allow_default=not bool(cfg.policy))
            f_checks.append(CheckResult(f"{fw}:policy", "PASS", f"Loaded policy '{pol.workload}'"))
        except Exception as exc:
            f_checks.append(CheckResult(f"{fw}:policy", "FAIL", str(exc)))

        # Content-addressed artifact freshness
        frep = check_freshness(r, cfg)
        f_checks.append(
            CheckResult(
                f"{fw}:freshness",
                "PASS" if frep.fresh else "MISSING_EVIDENCE",
                frep.reason,
                frep.to_dict(),
            )
        )

        # Required tools ONLY for this framework
        req_tools = list(cfg.tools)
        if not req_tools and cfg.build_cmd:
            if "cargo" in cfg.build_cmd or "rustc" in cfg.build_cmd or "verus" in cfg.build_cmd:
                req_tools.append("rustc")
        missing_tools = [t for t in req_tools if _discover_tool(t) is None]
        if missing_tools:
            f_checks.append(CheckResult(f"{fw}:tools", "MISSING_EVIDENCE", f"Missing required tool(s): {', '.join(missing_tools)}"))
        elif req_tools:
            f_checks.append(CheckResult(f"{fw}:tools", "PASS", f"Found tools: {', '.join(req_tools)}"))

        # JAX x64 check only if framework declares jax_init
        if cfg.jax_init:
            try:
                import jax

                x64 = bool(jax.config.jax_enable_x64)
                f_checks.append(
                    CheckResult(
                        f"{fw}:jax",
                        "PASS" if x64 else "FAIL",
                        f"JAX {jax.__version__} ({hw.get('jax_platform')}, x64={x64})"
                        + ("" if x64 else " — float64 disabled!"),
                    )
                )
            except Exception as exc:
                f_checks.append(CheckResult(f"{fw}:jax", "MISSING_EVIDENCE", f"JAX unavailable: {exc}"))

        # Profile dataset readiness (via real profile resolver; hash mismatch -> FAIL)
        if cfg.profiles:
            from .profiles import ProfileHashMismatchError, ProfileMissingError, resolve_profile

            prof_state = {}
            prof_verdict = "PASS"
            for pname in cfg.profiles:
                try:
                    rp = resolve_profile(fw, pname, repo=r, verify_hashes=True)
                    prof_state[pname] = f"ready ({rp.input_sha256[:10]})"
                except ProfileHashMismatchError as exc:
                    prof_state[pname] = f"HASH_MISMATCH ({exc})"
                    prof_verdict = "FAIL"
                except ProfileMissingError:
                    prof_state[pname] = f"unmapped ({cfg.profiles[pname].input})"
            f_checks.append(CheckResult(f"{fw}:profiles", prof_verdict, ", ".join(f"{k}:{v}" for k, v in prof_state.items()), prof_state))

        fw_reports[fw] = {
            "verdict": combine_verdicts(f_checks),
            "checks": [c.to_dict() for c in f_checks],
        }
        checks.extend(f_checks)

    return {
        "schema": 1,
        "repo": str(r),
        "target": target.name,
        "verdict": combine_verdicts(checks),
        "checks": [c.to_dict() for c in checks],
        "frameworks": fw_reports,
    }


def render_doctor_text(report: Dict[str, Any]) -> str:
    lines = [
        f"=== hepqual doctor ({Path(report['repo']).name} · target={report['target']}): {report['verdict']} ===",
    ]
    for c in report["checks"]:
        lines.append(f"  [{c['verdict']}] {c['name']}: {c['detail']}")
    return "\n".join(lines)
