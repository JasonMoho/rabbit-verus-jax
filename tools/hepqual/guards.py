"""Automated anti-creep architectural guards, `emit_jax` AST translation validator, and optional AD-NaN fuzzer."""

from __future__ import annotations

import ast
import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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


def _call_name(node: ast.Call) -> str:
    fn = node.func
    parts: List[str] = []
    while isinstance(fn, ast.Attribute):
        parts.append(fn.attr)
        fn = fn.value
    if isinstance(fn, ast.Name):
        parts.append(fn.id)
    return ".".join(reversed(parts))


def canonical_kernel_graph_digest(fn_node: ast.FunctionDef) -> Tuple[str, List[str]]:
    """Independently parse a restricted Verus-emitted JAX kernel into a canonical op-graph digest."""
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
                    if not (
                        cname.startswith(_ALLOWED_CALL_PREFIXES)
                        or cname.startswith("_")
                        or cname.isidentifier()
                    ):
                        violations.append(f"{fn_node.name}: disallowed call target {cname!r}")
                    if cname in ("eval", "exec", "open", "__import__", "setattr", "delattr", "print"):
                        violations.append(f"{fn_node.name}: forbidden builtin call {cname!r}")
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
        file_fns = 0
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                file_fns += 1
                total_fns += 1
                dig, errs = canonical_kernel_graph_digest(node)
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

    # 1. SCETlib structural one-writer AST invariants
    if "scetlib" in targets:
        sr = framework_root("scetlib", root=root)
        if sr is not None:
            sh_path = sr / "scetlib_jax" / "_sharding.py"
            cr_path = sr / "scetlib_jax" / "cache_reader.py"
            if sh_path.is_file() and cr_path.is_file():
                sh_src = sh_path.read_text(encoding="utf-8")
                cr_src = cr_path.read_text(encoding="utf-8")
                sh_tree = ast.parse(sh_src, filename=str(sh_path))
                update_mode_checks = 0
                for node in sh_tree.body:
                    if isinstance(node, ast.FunctionDef) and node.name == "update_sharded_muf_cells":
                        for sub in ast.walk(node):
                            if isinstance(sub, ast.Compare) and isinstance(sub.left, ast.Attribute):
                                if isinstance(sub.left.value, ast.Name) and sub.left.value.id == "plan" and sub.left.attr == "mode":
                                    update_mode_checks += 1
                if update_mode_checks > max_update_mode_branches:
                    violations.append(
                        f"update_sharded_muf_cells has {update_mode_checks} plan.mode branches (limit: {max_update_mode_branches})"
                    )
                cr_tree = ast.parse(cr_src, filename=str(cr_path))
                for node in ast.walk(cr_tree):
                    if isinstance(node, ast.ExceptHandler):
                        for st in ast.walk(node):
                            if isinstance(st, ast.Assign):
                                for tgt in st.targets:
                                    if isinstance(tgt, ast.Name) and tgt.id == "need_muf_poly":
                                        violations.append(
                                            f"cache_reader.py:{st.lineno} silently mutates need_muf_poly inside an except handler!"
                                        )
                metrics["scetlib_update_mode_branches"] = update_mode_checks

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
            n_lines = path.read_text(encoding="utf-8").count("\n") + 1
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


def run_all_guards(framework: str = "all", *, include_ad_fuzz: bool = False) -> List[CheckResult]:
    kfiles = _discover_kernel_files(framework)
    results: List[CheckResult] = []
    if kfiles:
        results.append(check_emit_jax_translation(kfiles))
        if include_ad_fuzz:
            results.append(check_ir_ad_fuzzer(kfiles))
    results.append(check_jax_precision_guards(framework=framework))
    results.append(check_complexity_and_one_writer_guards(framework=framework))
    results.append(check_waivers())
    return results
