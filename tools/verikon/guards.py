"""Automated anti-creep architectural guards, `emit_jax` AST translation validator, and optional AD-NaN fuzzer."""

from __future__ import annotations

import ast
import hashlib
import json
import os
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .contracts import CheckResult
from .paths import active_manifest, framework_config, framework_root, rabbit_python_root, repo_root

ROOT = repo_root()

# Allowed pure expression AST nodes inside restricted Verus-emitted JAX kernels (`_verified_kernels.py`)
_ALLOWED_EXPR_NODES = (
    ast.Name,
    ast.Constant,
    ast.BinOp,
    ast.UnaryOp,
    ast.Compare,
    ast.BoolOp,
    ast.Call,
    ast.Attribute,
    ast.Subscript,
    ast.Tuple,
    ast.List,
    ast.Slice,
    ast.IfExp,
    ast.Load,
    ast.Store,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.MatMult,
    ast.Div,
    ast.Pow,
    ast.FloorDiv,
    ast.Mod,
    ast.USub,
    ast.UAdd,
    ast.Not,
    ast.Invert,
    ast.BitAnd,
    ast.BitOr,
    ast.BitXor,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.And,
    ast.Or,
    ast.keyword,
)

# Strictly allowlisted pure numeric/JAX function prefixes in emitted SSA kernels
_ALLOWED_CALL_PREFIXES = (
    "jnp.",
    "jax.lax.",
    "jax.scipy.",
    "jax.nn.",
    "jax.ops.",
    "lax.",
    "float",
    "int",
    "max",
    "min",
    "abs",
    "tuple",
    "len",
)


_ALLOWED_BARE_CALLS = frozenset({
    "float",
    "int",
    "max",
    "min",
    "abs",
    "tuple",
    "len",
})
_ALLOWED_ATTR_PREFIXES = tuple(p for p in _ALLOWED_CALL_PREFIXES if p.endswith("."))
_ALLOWED_ARRAY_METHODS = frozenset({
    "astype",
    "reshape",
    "transpose",
    "squeeze",
    "ravel",
})
_ALLOWED_AT_METHODS = frozenset({
    "add",
    "set",
    "multiply",
    "min",
    "max",
})
_FORBIDDEN_BUILTIN_CALLS = frozenset({
    "eval",
    "exec",
    "open",
    "__import__",
    "setattr",
    "delattr",
    "getattr",
    "globals",
    "locals",
    "vars",
    "compile",
    "breakpoint",
    "input",
    "print",
})


def _call_name(node: ast.Call) -> str:
    fn = node.func
    parts: List[str] = []
    while isinstance(fn, ast.Attribute):
        parts.append(fn.attr)
        fn = fn.value
    if isinstance(fn, ast.Name):
        parts.append(fn.id)
    return ".".join(reversed(parts))


def _is_allowed_kernel_call(node: ast.Call, defined_funcs: Set[str]) -> bool:
    """Allow only `_ALLOWED_CALL_PREFIXES`, safe pure JAX array methods, and same-module helpers."""
    fn = node.func
    if isinstance(fn, ast.Name):
        return fn.id in _ALLOWED_BARE_CALLS or fn.id in defined_funcs
    if isinstance(fn, ast.Attribute):
        cname = _call_name(node)
        if cname.startswith(_ALLOWED_ATTR_PREFIXES):
            return True
        if fn.attr in _ALLOWED_ARRAY_METHODS:
            return True
        if (
            fn.attr in _ALLOWED_AT_METHODS
            and isinstance(fn.value, ast.Subscript)
            and isinstance(fn.value.value, ast.Attribute)
            and fn.value.value.attr == "at"
        ):
            return True
    return False


def canonical_kernel_graph_digest(
    fn_node: ast.FunctionDef,
    *,
    defined_funcs: Optional[Set[str]] = None,
) -> Tuple[str, List[str]]:
    """Independently parse a restricted Verus-emitted JAX kernel into a canonical op-graph digest."""
    allowed_helpers: Set[str] = set(defined_funcs) if defined_funcs is not None else set()
    violations: List[str] = []
    tokens: List[str] = [f"fn:{fn_node.name}({','.join(a.arg for a in fn_node.args.args)})"]

    for stmt in fn_node.body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            continue
        if isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.Return)):
            for sub in ast.walk(stmt):
                if isinstance(sub, (ast.Assign, ast.AnnAssign, ast.Return)):
                    continue
                if not isinstance(sub, _ALLOWED_EXPR_NODES):
                    violations.append(f"{fn_node.name}: disallowed AST node {type(sub).__name__}")
                if isinstance(sub, ast.Call):
                    cname = _call_name(sub)
                    if cname in _FORBIDDEN_BUILTIN_CALLS:
                        violations.append(f"{fn_node.name}: forbidden builtin call {cname!r}")
                    elif not _is_allowed_kernel_call(sub, allowed_helpers):
                        violations.append(f"{fn_node.name}: disallowed call target {cname!r}")
            tokens.append(ast.dump(stmt, include_attributes=False))
        else:
            violations.append(f"{fn_node.name}: disallowed statement {type(stmt).__name__} (expected pure SSA Assign/Return)")

    digest = hashlib.sha256("\n".join(tokens).encode("utf-8")).hexdigest()[:24]
    return digest, violations


def check_emit_jax_translation(kernel_files: Sequence[Path]) -> CheckResult:
    """Validate emitted JAX kernel files against the restricted pure-SSA grammar + op-swap self-test."""
    total_fns = 0
    violations: List[str] = []
    digests: Dict[str, str] = {}

    for kpath in kernel_files:
        if not kpath.is_file():
            violations.append(f"Missing emitted kernel file: {kpath}")
            continue
        src = kpath.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(kpath))
        defined_funcs: Set[str] = {
            node.name for node in tree.body if isinstance(node, ast.FunctionDef)
        }
        file_fns = 0
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                file_fns += 1
                total_fns += 1
                dig, errs = canonical_kernel_graph_digest(node, defined_funcs=defined_funcs)
                digests[f"{kpath.parent.name}:{node.name}"] = dig
                violations.extend(errs)
        if file_fns == 0:
            violations.append(f"No public kernels found in {kpath}")

    # Self-test mutation: swapping `+` for `-` in a synthetic SSA kernel MUST change its canonical digest!
    good_ast = ast.parse("def k(a, b):\n    r0 = a + b\n    return r0\n").body[0]
    bad_ast = ast.parse("def k(a, b):\n    r0 = a - b\n    return r0\n").body[0]
    assert isinstance(good_ast, ast.FunctionDef) and isinstance(bad_ast, ast.FunctionDef)
    d_good, e_good = canonical_kernel_graph_digest(good_ast)
    d_bad, e_bad = canonical_kernel_graph_digest(bad_ast)
    if e_good or e_bad or d_good == d_bad:
        violations.append("Translation validator failed op-swap self-test (+ vs - produced same digest)")

    if violations:
        return CheckResult(
            "emit_jax_translation_guard",
            "FAIL",
            f"{len(violations)} violation(s): {violations[0]}",
            {"total_kernels": total_fns, "violations": violations[:10]},
        )
    rel_files = []
    root = repo_root()
    for p in kernel_files:
        try:
            rel_files.append(str(p.relative_to(root)))
        except ValueError:
            rel_files.append(str(p.name))
    return CheckResult(
        "emit_jax_translation_guard",
        "PASS",
        f"Validated {total_fns} emitted SSA kernels across {len(kernel_files)} file(s) + op-swap self-test",
        {"total_kernels": total_fns, "files": rel_files},
    )


def check_ir_ad_fuzzer(kernel_files: Sequence[Path]) -> CheckResult:
    """Probe forward values and 1st-order JAX autodiff gradients across all emitted kernels and singularity corners."""
    if not kernel_files:
        return CheckResult("ir_ad_fuzzer", "PASS", "No emitted JAX kernels in scope")
    from .ad_fuzz import fuzz_kernels_file

    total_k = 0
    total_corners = 0
    failures: List[Dict[str, str]] = []
    for kpy in kernel_files:
        rep = fuzz_kernels_file(kpy)
        total_k += int(rep["total_kernels"])
        total_corners += int(rep["corner_checks"])
        failures.extend(rep["failures"])
    if failures:
        first = failures[0]
        return CheckResult(
            "ir_ad_fuzzer",
            "FAIL",
            f"{len(failures)} AD/value failure(s); first: {first['kernel']} [{first['scenario']}] ({first['stage']}): {first['error']}",
            {"total_kernels": total_k, "corner_checks": total_corners, "failures": failures[:10]},
        )
    return CheckResult(
        "ir_ad_fuzzer",
        "PASS",
        f"All {total_k} emitted kernels and {total_corners} AD-singularity corners finite",
        {"total_kernels": total_k, "corner_checks": total_corners},
    )


def _target_frameworks(framework: str) -> Tuple[str, ...]:
    root = repo_root()
    m = active_manifest(root)
    if framework != "all":
        return (framework,)
    if m is not None:
        return tuple(m.frameworks.keys())
    return ("scetlib", "rabbit", "narf", "guinea-pig", "egm_tnp", "recoil")


def check_jax_precision_guards(framework: str = "all") -> CheckResult:
    """Verify every JAX framework sets `jax_enable_x64=True` and `jax_default_matmul_precision='highest'`."""
    root = repo_root()
    jax_pkgs: List[Tuple[str, Path]] = []
    for fw in _target_frameworks(framework):
        cfg = framework_config(fw, root=root)
        if cfg is not None:
            init_p = cfg.jax_init_path(root)
            if init_p is not None:
                jax_pkgs.append((fw, init_p))
            continue
        if fw == "scetlib":
            r = framework_root("scetlib", root=root)
            if r is not None:
                jax_pkgs.append(("scetlib", r / "scetlib_jax" / "__init__.py"))
        elif fw == "rabbit":
            r = rabbit_python_root(root=root)
            if r is not None:
                jax_pkgs.append(("rabbit", r / "rabbit_jax" / "__init__.py"))
        elif fw == "egm_tnp":
            r = framework_root("egm_tnp", root=root)
            if r is not None:
                jax_pkgs.append(("egm_tnp", r / "tnp_jax" / "__init__.py"))
        elif fw == "recoil":
            r = framework_root("recoil", root=root)
            if r is not None:
                jax_pkgs.append(("recoil", r / "recoil_cal" / "__init__.py"))

    if not jax_pkgs:
        return CheckResult("jax_precision_tf32_guard", "PASS", f"No JAX package in scope for '{framework}'")

    violations: List[str] = []
    checked: List[str] = []
    for fw, init_p in jax_pkgs:
        if not init_p.is_file():
            violations.append(f"{fw}: missing {init_p}")
            continue
        src = init_p.read_text(encoding="utf-8")
        checked.append(fw)
        if "jax_enable_x64" not in src:
            violations.append(f"{fw}: {init_p.name} does not enable jax_enable_x64")
        if "jax_default_matmul_precision" not in src or "highest" not in src:
            violations.append(f"{fw}: {init_p.name} does not set jax_default_matmul_precision='highest' (TF32 hazard on H100/H200)")

    if violations:
        return CheckResult("jax_precision_tf32_guard", "FAIL", "; ".join(violations), {"checked": checked})
    return CheckResult(
        "jax_precision_tf32_guard",
        "PASS",
        f"Verified x64 + matmul_precision='highest' across {len(checked)} JAX framework(s): {', '.join(checked)}",
        {"checked": checked},
    )


def check_complexity_and_one_writer_guards(
    *,
    framework: str = "all",
    sharding_max_lines: Optional[int] = None,
    cache_reader_max_lines: Optional[int] = None,
    max_update_mode_branches: int = 2,
) -> CheckResult:
    """AST & line-count ratchet guarding against orchestration creep and duplicate state writers."""
    root = repo_root()
    violations: List[str] = []
    metrics: Dict[str, Any] = {}
    targets = _target_frameworks(framework)

    # 1. Domain plugin structural AST guards (e.g. HEP SCETlib one-writer invariants live in HEP_PLUGIN)
    try:
        from verikon.plugins import resolve_repo_plugin
        dom_plugin, _ = resolve_repo_plugin(root)
    except Exception:
        dom_plugin = None
    if dom_plugin is not None and callable(dom_plugin.extra_guards) and dom_plugin.domain_id == "hep":
        from verikon.plugins import _hep_domain_guards
        for dchk in _hep_domain_guards(root, targets, max_update_mode_branches=max_update_mode_branches):
            metrics.update(dchk.metrics)
            if dchk.verdict != "PASS":
                violations.append(dchk.detail)

    # 2. Declarative line-count ratchets from `hepqual.toml` (falling back to built-in defaults)
    ratchet_checks: List[Tuple[str, Optional[Path], int]] = []
    for fw in targets:
        cfg = framework_config(fw, root=root)
        fw_dir = framework_root(fw, root=root)
        if cfg is not None and cfg.ratchets and fw_dir is not None:
            for rel_f, limit in cfg.ratchets.items():
                eff_limit = limit
                if fw == "scetlib" and rel_f.endswith("_sharding.py") and sharding_max_lines is not None:
                    eff_limit = sharding_max_lines
                elif fw == "scetlib" and rel_f.endswith("cache_reader.py") and cache_reader_max_lines is not None:
                    eff_limit = cache_reader_max_lines
                lbl = f"{fw}_{Path(rel_f).stem}".replace("-", "_")
                ratchet_checks.append((lbl, fw_dir / rel_f, eff_limit))
            continue
        # Fallback defaults when `hepqual.toml` is absent
        if fw == "scetlib" and fw_dir is not None:
            ratchet_checks.append(("scetlib_sharding", fw_dir / "scetlib_jax" / "_sharding.py", sharding_max_lines or 2250))
            ratchet_checks.append(("scetlib_cache_reader", fw_dir / "scetlib_jax" / "cache_reader.py", cache_reader_max_lines or 3900))
        elif fw == "rabbit":
            r = rabbit_python_root(root=root)
            ratchet_checks.append(("rabbit_fitter", (r / "rabbit_jax" / "fitter.py") if r else None, 1450))
        elif fw == "narf" and fw_dir is not None:
            ratchet_checks.append(("narf_histutils", fw_dir / "narf_verus" / "histutils.py", 2300))
        elif fw == "egm_tnp" and fw_dir is not None:
            ratchet_checks.append(("egm_tnp_fitter", fw_dir / "tnp_jax" / "fitter.py", 2600))
        elif fw == "recoil" and fw_dir is not None:
            ratchet_checks.append(("recoil_fitter", fw_dir / "recoil_cal" / "fitter.py", 1100))
        elif fw == "guinea-pig" and fw_dir is not None:
            ratchet_checks.append(("guinea_simulation", fw_dir / "src" / "simulation.rs", 1500))

    for label, path, limit in ratchet_checks:
        if path is not None and path.is_file():
            raw_txt = path.read_text(encoding="utf-8")
            # Match Rust `str::lines().count()` (LF / CRLF only; never split on U+2028/U+0085/\x0b)
            if not raw_txt:
                n_lines = 0
            else:
                parts = raw_txt.split("\n")
                if parts and parts[-1] == "":
                    parts.pop()
                n_lines = len(parts)
            metrics[f"{label}_lines"] = n_lines
            if n_lines > limit:
                violations.append(f"{path.name} ({label}) grew to {n_lines} lines (ratchet limit: {limit})")

    if violations:
        return CheckResult("complexity_and_one_writer", "FAIL", "; ".join(violations), metrics)
    summary = ", ".join(f"{k}={v}" for k, v in metrics.items())
    return CheckResult("complexity_and_one_writer", "PASS", f"Ratchet clean ({summary})", metrics)


def check_waivers(waiver_path: Optional[Path] = None) -> CheckResult:
    """Verify no qualification waivers have expired."""
    wpath = waiver_path or (Path(__file__).resolve().parent / "waivers.json")
    if not wpath.is_file():
        return CheckResult("waiver_expiry", "PASS", "No active qualification waivers")
    data = json.loads(wpath.read_text(encoding="utf-8"))
    today = date.today()
    expired = []
    for w in data.get("waivers", []):
        exp = date.fromisoformat(str(w["expires"]))
        if exp < today:
            expired.append(f"{w.get('id', '?')} expired {exp.isoformat()} ({w.get('reason', '')})")
    if expired:
        return CheckResult("waiver_expiry", "FAIL", f"Expired waivers: {'; '.join(expired)}", {"expired": expired})
    return CheckResult("waiver_expiry", "PASS", f"{len(data.get('waivers', []))} active waiver(s), 0 expired")


def _discover_kernel_files(framework: str) -> List[Path]:
    root = repo_root()
    kfiles: List[Path] = []
    for fw in _target_frameworks(framework):
        cfg = framework_config(fw, root=root)
        if cfg is not None:
            kp = cfg.kernels_path(root)
            if kp is not None and kp.is_file():
                kfiles.append(kp)
            continue
        if fw == "scetlib":
            sr = framework_root("scetlib", root=root)
            if sr is not None and (sr / "scetlib_jax" / "_verified_kernels.py").is_file():
                kfiles.append(sr / "scetlib_jax" / "_verified_kernels.py")
        elif fw == "rabbit":
            rr = rabbit_python_root(root=root)
            if rr is not None and (rr / "rabbit_jax" / "_verified_kernels.py").is_file():
                kfiles.append(rr / "rabbit_jax" / "_verified_kernels.py")
    return kfiles


def check_fp_bounds(
    framework: str = "all",
    *,
    policy_path: Optional[Path] = None,
) -> CheckResult:
    """Verify outward-rounded Interval-Taylor FP64 kernel ceilings and static quantization sensitivity."""
    from .fp_bounds import run_fp_bounds_policy

    return run_fp_bounds_policy(framework=framework, policy_path=policy_path)


def check_hlo_guard(
    framework: str = "all",
    *,
    policy_path: Optional[Path] = None,
) -> CheckResult:
    """Audit lowered XLA HLO precision, mixed-dtype dot_general lowerings, and compiled temp buffers."""
    from .hlo_guard import run_hlo_guard

    fws = None if framework == "all" else [framework]
    return run_hlo_guard(policy_path=policy_path, frameworks=fws)


def check_ffi_gen(
    framework: str = "all",
    *,
    specs: Optional[Sequence[Path]] = None,
    root: Optional[Path] = None,
) -> CheckResult:
    """Verify single-spec `verus_ffi_gen` Rust, C++17 header, Python ctypes, and dylib exports."""
    from .ffi_gen import run_ffi_gen_guard

    if specs is not None:
        return run_ffi_gen_guard(specs=specs)
    r = (root or repo_root()).resolve()
    if framework != "all":
        fw_specs = _discover_fw_ffi_specs_for_name(framework, r)
        if not fw_specs:
            return CheckResult(
                "verus_ffi_gen",
                "FAIL",
                f"No ffi_spec.toml manifest found for framework '{framework}'",
                {"framework": framework, "specs": []},
            )
        return run_ffi_gen_guard(specs=fw_specs)
    plan = resolve_backend_guard_plan(framework="all", root=r)
    all_specs: List[Path] = []
    seen_all: Set[Path] = set()
    for fw_specs in (plan.get("ffi_specs_by_fw") or {}).values():
        for sp in fw_specs:
            rsp = Path(sp).resolve()
            if rsp not in seen_all:
                seen_all.add(rsp)
                all_specs.append(rsp)
    all_specs.sort()
    if all_specs:
        return run_ffi_gen_guard(specs=all_specs)
    return run_ffi_gen_guard()


def _discover_fw_ffi_specs_for_name(fw: str, repo: Path) -> List[Path]:
    """Discover `ffi_spec.toml` manifests owned strictly by framework `fw`.

    Walks `fw`'s root directory recursively while excluding any spec that falls
    inside a more-specifically declared child framework's root directory.
    """
    from .config import load_manifest

    cfg = framework_config(fw, root=repo)
    if cfg is None:
        return []
    r = repo.resolve()
    fw_dir = cfg.root_dir(r).resolve()
    if not fw_dir.is_dir():
        return []

    # Collect strictly nested child framework roots so parent frameworks never inherit child specs
    child_roots: List[Path] = []
    try:
        m = load_manifest(r, strict=False)
        for other_fw, other_cfg in m.frameworks.items():
            if other_fw == fw:
                continue
            odir = other_cfg.root_dir(r).resolve()
            if odir != fw_dir:
                try:
                    odir.relative_to(fw_dir)
                    child_roots.append(odir)
                except ValueError:
                    pass
    except Exception:
        pass

    skip_dirs = {".git", "target", "build", "__pycache__", ".venv", "node_modules", ".lake"}
    specs: List[Path] = []
    seen: Set[Path] = set()
    for dirpath, dirnames, filenames in os.walk(fw_dir):
        cur_dir = Path(dirpath).resolve()
        # Prune excluded build/cache dirs AND strictly nested child framework roots
        kept_dirs: List[str] = []
        for d in sorted(dirnames):
            if d in skip_dirs:
                continue
            cand_dir = (cur_dir / d).resolve()
            if any(cand_dir == cr for cr in child_roots):
                continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs
        if "ffi_spec.toml" in filenames:
            raw_cand = cur_dir / "ffi_spec.toml"
            if raw_cand.is_symlink():
                continue
            cand = raw_cand.resolve()
            # Resolved specification MUST stay confined inside its owning framework root
            # and outside any strictly nested child framework root!
            if not (cand == fw_dir or fw_dir in cand.parents):
                continue
            if cand not in seen and not any(
                (cand == cr or cr in cand.parents) for cr in child_roots
            ):
                seen.add(cand)
                specs.append(cand)
    specs.sort()
    return specs


def audited_hlo_fws_from_results(results: Sequence[CheckResult]) -> Set[str]:
    """Extract framework names verified by passing `hlo_guard` checks."""
    out: Set[str] = set()
    for r in results:
        if r.verdict != "PASS":
            continue
        if "hlo" not in r.name.lower():
            continue
        raw_fws = (r.metrics or {}).get("frameworks")
        if isinstance(raw_fws, (list, tuple, set)):
            for fw_name in raw_fws:
                s = str(fw_name).strip()
                if s:
                    out.add(s)
    return out


def audited_ffi_specs_from_results(results: Sequence[CheckResult]) -> Set[Path]:
    """Extract resolved `ffi_spec.toml` paths verified by passing `verus_ffi_gen` checks."""
    out: Set[Path] = set()
    for r in results:
        if r.verdict != "PASS":
            continue
        if r.name != "verus_ffi_gen" and not r.name.startswith("ffi_gen"):
            continue
        raw_specs = (r.metrics or {}).get("specs")
        if isinstance(raw_specs, (list, tuple)):
            for sp in raw_specs:
                try:
                    out.add(Path(str(sp)).resolve())
                except Exception:
                    pass
    return out


def check_ptx_guard(ptx_paths: Sequence[Path]) -> CheckResult:
    """Audit compiled NVIDIA PTX files for FP32/TF32 downgrades, fast-math approx ops, spills, and divergent barriers."""
    from .ptx_guard import audit_ptx_files

    return audit_ptx_files(ptx_paths)


def _expand_ptx_file_paths(paths: Sequence[Path]) -> Set[Path]:
    """Expand PTX file or directory paths into resolved concrete `.ptx` file paths."""
    out: Set[Path] = set()
    for p in paths:
        rp = Path(p).resolve()
        if rp.is_dir():
            for cand in sorted(rp.rglob("*")):
                if cand.is_file() and cand.suffix.lower() == ".ptx":
                    out.add(cand.resolve())
        elif rp.is_file():
            out.add(rp)
    return out


def _resolve_fw_ptx_files(cfg: Any, repo: Path) -> Tuple[List[Path], bool]:
    """Return `(resolved_ptx_files, has_missing_entry)` for a manifest framework."""
    found: List[Path] = []
    seen: Set[Path] = set()
    has_missing = False
    bases = (cfg.root_dir(repo), repo.resolve())
    for raw in cfg.ptx_paths:
        entry_hits: Set[Path] = set()
        for base in bases:
            if any(ch in raw for ch in "*?["):
                for hit in sorted(base.glob(raw)):
                    entry_hits.update(_expand_ptx_file_paths([hit]))
            else:
                cand = (base / raw).resolve()
                if cand.exists():
                    entry_hits.update(_expand_ptx_file_paths([cand]))
            if entry_hits:
                break
        if not entry_hits:
            has_missing = True
        for p in sorted(entry_hits):
            if p not in seen:
                seen.add(p)
                found.append(p)
    return found, has_missing


def audited_ptx_paths_from_results(results: Sequence[CheckResult]) -> Set[Path]:
    """Extract the exact set of resolved `.ptx` file paths that were audited AND passed."""
    audited: Set[Path] = set()
    for c in results:
        if c.name != "ptx_guard" or c.verdict != "PASS":
            continue
        metrics = c.metrics or {}
        raw_paths = metrics.get("audited_paths")
        if isinstance(raw_paths, list) and raw_paths:
            for item in raw_paths:
                if isinstance(item, str) and item.strip():
                    audited.add(Path(item).resolve())
            continue
        files_rep = metrics.get("files")
        if isinstance(files_rep, list):
            for entry in files_rep:
                if isinstance(entry, dict) and isinstance(entry.get("source"), str) and entry["source"].strip():
                    audited.add(Path(entry["source"]).resolve())
    return audited


def resolve_backend_guard_plan(
    framework: str = "all",
    *,
    root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Derive active boundary guards from declarative `backends` in `verikon.toml` / `hepqual.toml`."""
    r = (root or repo_root()).resolve()
    targets = _target_frameworks(framework)
    backends_by_fw: Dict[str, List[str]] = {}
    ptx_files_by_fw: Dict[str, List[Path]] = {}
    ffi_specs_by_fw: Dict[str, List[Path]] = {}
    all_backends: set[str] = set()
    ptx_files: List[Path] = []
    missing_cuda_fws: List[str] = []
    missing_ffi_fws: List[str] = []
    lean4_fws: List[str] = []
    missing_lean4_fws: List[str] = []
    seen_ptx: set[Path] = set()

    for fw in targets:
        cfg = framework_config(fw, root=r)
        if cfg is None:
            continue
        b_list = list(cfg.backends)
        backends_by_fw[fw] = b_list
        all_backends.update(b_list)
        fw_ffi_specs = _discover_fw_ffi_specs_for_name(fw, r)
        ffi_specs_by_fw[fw] = fw_ffi_specs
        if "c-ffi" in b_list and not fw_ffi_specs:
            missing_ffi_fws.append(fw)
        fw_ptx, has_missing_ptx = _resolve_fw_ptx_files(cfg, r)
        ptx_files_by_fw[fw] = fw_ptx
        for p in fw_ptx:
            if p not in seen_ptx:
                seen_ptx.add(p)
                ptx_files.append(p)
        if "cuda-ptx" in b_list and (not fw_ptx or has_missing_ptx):
            missing_cuda_fws.append(fw)
        if "lean4" in b_list:
            ldir = (r / cfg.lean_dir) if cfg.lean_dir else None
            has_lean = False
            if ldir is not None:
                if ldir.is_file() and ldir.suffix.lower() == ".lean":
                    has_lean = True
                elif ldir.is_dir():
                    for dirpath, dirnames, filenames in os.walk(ldir):
                        dirnames[:] = [d for d in dirnames if d != ".lake"]
                        if any(Path(fn).suffix.lower() == ".lean" for fn in filenames):
                            has_lean = True
                            break
            if has_lean:
                lean4_fws.append(fw)
            else:
                missing_lean4_fws.append(fw)

    return {
        "targets": targets,
        "backends_by_fw": backends_by_fw,
        "ptx_files_by_fw": ptx_files_by_fw,
        "ffi_specs_by_fw": ffi_specs_by_fw,
        "ad_fuzz": "jax-xla" in all_backends,
        "fp_bounds": "jax-xla" in all_backends,
        "hlo": "jax-xla" in all_backends,
        "ffi_gen": "c-ffi" in all_backends,
        "cuda_ptx": ("cuda-ptx" in all_backends) or bool(ptx_files),
        "ptx_files": ptx_files,
        "missing_cuda_fws": missing_cuda_fws,
        "missing_ffi_fws": missing_ffi_fws,
        "lean4_fws": lean4_fws,
        "missing_lean4_fws": missing_lean4_fws,
    }


def compute_unverified_backends(
    framework: str = "all",
    *,
    run_hlo: bool = False,
    run_ffi_gen: bool = False,
    run_ptx: bool = False,
    run_lean: bool = False,
    auto_backends: bool = False,
    audited_ptx_paths: Optional[Sequence[Path] | Set[Path]] = None,
    audited_ffi_specs: Optional[Sequence[Path] | Set[Path]] = None,
    audited_lean_fws: Optional[Sequence[str] | Set[str]] = None,
    audited_hlo_fws: Optional[Sequence[str] | Set[str]] = None,
    root: Optional[Path] = None,
) -> List[str]:
    """Return declared manifest backends that were NOT exercised by this guard invocation.

    For `jax-xla`, `cuda-ptx`, `c-ffi`, and `lean4`, a framework is marked verified ONLY when
    its own declared artifacts/policies/checks exist AND passed inspection (preventing one
    framework's HLO, PTX, `ffi_spec.toml`, or Lean check from crediting another).
    """
    plan = resolve_backend_guard_plan(framework=framework, root=root)
    missing_cuda = set(plan["missing_cuda_fws"])
    missing_ffi = set(plan["missing_ffi_fws"])
    missing_lean4 = set(plan["missing_lean4_fws"])
    ptx_files_by_fw: Dict[str, List[Path]] = plan["ptx_files_by_fw"]
    ffi_specs_by_fw: Dict[str, List[Path]] = plan["ffi_specs_by_fw"]
    resolved_audited_ptx: Optional[Set[Path]] = (
        _expand_ptx_file_paths(list(audited_ptx_paths))
        if audited_ptx_paths is not None
        else None
    )
    resolved_audited_ffi: Optional[Set[Path]] = (
        {Path(p).resolve() for p in audited_ffi_specs}
        if audited_ffi_specs is not None
        else None
    )
    resolved_audited_lean: Optional[Set[str]] = (
        {str(x) for x in audited_lean_fws}
        if audited_lean_fws is not None
        else None
    )
    resolved_audited_hlo: Optional[Set[str]] = (
        {str(x) for x in audited_hlo_fws}
        if audited_hlo_fws is not None
        else None
    )

    unverified: List[str] = []
    for fw, b_list in plan["backends_by_fw"].items():
        for b in b_list:
            if b == "rust-cpu":
                continue
            if b == "jax-xla":
                if resolved_audited_hlo is not None:
                    if fw in resolved_audited_hlo:
                        continue
                elif auto_backends or run_hlo:
                    continue
            if b == "c-ffi":
                req_ffi = set(ffi_specs_by_fw.get(fw, []))
                if fw not in missing_ffi and req_ffi:
                    if resolved_audited_ffi is not None:
                        if req_ffi.issubset(resolved_audited_ffi):
                            continue
                    elif auto_backends or run_ffi_gen:
                        continue
                elif run_ffi_gen and resolved_audited_ffi is None and fw not in missing_ffi:
                    continue
            if b == "cuda-ptx":
                req_ptx = set(ptx_files_by_fw.get(fw, []))
                if fw not in missing_cuda and req_ptx:
                    if resolved_audited_ptx is not None:
                        if req_ptx.issubset(resolved_audited_ptx):
                            continue
                    elif auto_backends:
                        continue
            if b == "lean4" and fw not in missing_lean4:
                if resolved_audited_lean is not None:
                    if fw in resolved_audited_lean:
                        continue
                elif auto_backends or run_lean:
                    continue
            unverified.append(f"{fw}:{b}")
    return unverified


def run_all_guards(
    framework: str = "all",
    *,
    include_ad_fuzz: bool = False,
    run_fp_bounds: bool = False,
    run_hlo: bool = False,
    run_ffi_gen: bool = False,
    ptx_paths: Optional[Sequence[Path]] = None,
    auto_backends: bool = False,
) -> List[CheckResult]:
    plan = resolve_backend_guard_plan(framework=framework) if auto_backends else None
    eff_ad_fuzz = bool(include_ad_fuzz or (plan["ad_fuzz"] if plan else False))
    eff_fp_bounds = bool(run_fp_bounds or (plan["fp_bounds"] if plan else False))
    eff_hlo = bool(run_hlo or (plan["hlo"] if plan else False))
    eff_ffi_gen = bool(run_ffi_gen or (plan["ffi_gen"] if plan else False))
    eff_ptx: List[Path] = list(ptx_paths) if ptx_paths else []
    if plan and plan["ptx_files"]:
        for p in plan["ptx_files"]:
            if p not in eff_ptx:
                eff_ptx.append(p)

    kfiles = _discover_kernel_files(framework)
    results: List[CheckResult] = []
    if kfiles:
        results.append(check_emit_jax_translation(kfiles))
        if eff_ad_fuzz:
            results.append(check_ir_ad_fuzzer(kfiles))
    results.append(check_jax_precision_guards(framework=framework))
    results.append(check_complexity_and_one_writer_guards(framework=framework))
    results.append(check_waivers())
    try:
        from .plugins import resolve_repo_plugin
        dom_plugin, _ = resolve_repo_plugin(repo_root())
        if dom_plugin is not None and callable(dom_plugin.extra_guards) and dom_plugin.domain_id != "hep":
            results.extend(dom_plugin.extra_guards(repo_root(), _target_frameworks(framework)))
    except Exception:
        pass
    if eff_fp_bounds:
        results.append(check_fp_bounds(framework=framework))
    if eff_hlo:
        results.append(check_hlo_guard(framework=framework))
    if eff_ffi_gen:
        results.append(check_ffi_gen(framework=framework))
    if plan and (plan["lean4_fws"] or plan["missing_lean4_fws"]):
        from .lean_check import run_lean_check

        r_root = repo_root()
        for lfw in plan["lean4_fws"] + plan["missing_lean4_fws"]:
            lcfg = framework_config(lfw, root=r_root)
            lfw_dir = framework_root(lfw, root=r_root)
            lchk, _ = run_lean_check(r_root, lfw_dir, lcfg, run_build=False, require_lean=True)
            results.append(
                CheckResult(
                    f"lean4_guard:{lfw}",
                    lchk.verdict,
                    lchk.detail,
                    lchk.metrics,
                )
            )
    if plan and plan["missing_cuda_fws"]:
        results.append(
            CheckResult(
                "ptx_guard",
                "FAIL",
                f"Framework(s) {plan['missing_cuda_fws']} declare backend 'cuda-ptx' in manifest but one or more declared ptx_paths matched zero .ptx files",
                {"missing_cuda_fws": plan["missing_cuda_fws"]},
            )
        )
    if eff_ptx:
        results.append(check_ptx_guard(eff_ptx))
    return results


def resolve_guard_verdict(
    base_verdict: str,
    unverified_backends: Sequence[str],
    *,
    strict: bool = False,
) -> Tuple[str, bool]:
    """Compute a consistent `(verdict, pass)` pair — NEVER emitting `verdict='PASS'` with `pass=False`.

    - Any failing check -> `(base_verdict, False)`
    - All static checks pass + `unverified_backends` non-empty:
      * `strict=True` -> `("FAIL", False)`
      * `strict=False` -> `("STATIC_PASS", True)`
    - All checks pass + `unverified_backends` empty -> `("PASS", True)`
    """
    if base_verdict != "PASS":
        return base_verdict, False
    if unverified_backends:
        if strict:
            return "FAIL", False
        return "STATIC_PASS", True
    return "PASS", True


def build_guard_json_report(
    *,
    framework: str,
    checks: Sequence[CheckResult],
    unverified_backends: Sequence[str],
    base_verdict: str,
    git_revision: str,
    worktree_dirty: bool,
    strict: bool = False,
) -> Dict[str, Any]:
    """Build a canonical, contradiction-free JSON guard report."""
    eff_verdict, guard_pass = resolve_guard_verdict(
        base_verdict, unverified_backends, strict=strict
    )
    return {
        "schema": 1,
        "kind": "guard",
        "framework": framework,
        "git_revision": git_revision,
        "worktree_dirty": worktree_dirty,
        "unverified_backends": list(unverified_backends),
        "verdict": eff_verdict,
        "pass": guard_pass,
        "checks": [c.to_dict() for c in checks],
    }


def render_guard_sarif(
    checks: Sequence[CheckResult],
    *,
    unverified_backends: Sequence[str] = (),
    strict: bool = False,
    version: str = "1.2.0",
) -> Dict[str, Any]:
    """Render Verikon guard results as a valid SARIF 2.1.0 document."""
    rules_by_id: Dict[str, Dict[str, Any]] = {}
    sarif_results: List[Dict[str, Any]] = []

    for c in checks:
        if c.name not in rules_by_id:
            rules_by_id[c.name] = {
                "id": c.name,
                "shortDescription": {"text": c.name},
            }
        if c.verdict != "PASS":
            level = "warning" if c.verdict in ("MISSING_EVIDENCE", "INCONCLUSIVE") else "error"
            entry: Dict[str, Any] = {
                "ruleId": c.name,
                "level": level,
                "message": {"text": c.detail or f"{c.name} returned {c.verdict}"},
            }
            metrics = c.metrics or {}
            uri = ""
            if isinstance(metrics.get("missing_path"), str):
                uri = metrics["missing_path"]
            elif isinstance(metrics.get("audited_paths"), list) and metrics["audited_paths"]:
                uri = str(metrics["audited_paths"][0])
            elif isinstance(metrics.get("files"), list) and metrics["files"]:
                first_f = metrics["files"][0]
                if isinstance(first_f, dict) and isinstance(first_f.get("source"), str):
                    uri = first_f["source"]
                elif isinstance(first_f, str):
                    uri = first_f
            if uri:
                entry["locations"] = [
                    {"physicalLocation": {"artifactLocation": {"uri": uri}}}
                ]
            sarif_results.append(entry)

    if unverified_backends:
        rules_by_id.setdefault(
            "unverified_backends",
            {
                "id": "unverified_backends",
                "shortDescription": {"text": "Declared manifest backends not verified in this guard run"},
            },
        )
        sarif_results.append({
            "ruleId": "unverified_backends",
            "level": "error" if strict else "warning",
            "message": {
                "text": f"Unverified declared backends: {', '.join(unverified_backends)}"
            },
        })

    return {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "Verikon",
                        "version": version,
                        "informationUri": "https://github.com/verikon-dev/verikon",
                        "rules": [rules_by_id[k] for k in sorted(rules_by_id)],
                    }
                },
                "results": sarif_results,
            }
        ],
    }
