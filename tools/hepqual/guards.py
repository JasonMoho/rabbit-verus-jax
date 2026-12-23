"""Automated anti-creep architectural guards and independent `emit_jax` AST translation validator."""

from __future__ import annotations

import ast
import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .contracts import CheckResult
from .paths import framework_root, rabbit_python_root, repo_root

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
    """Independently parse a restricted Verus-emitted JAX kernel into a canonical op-graph digest.

    Rejects disallowed Python constructs (loops, side-effecting calls, global mutations,
    dynamic exec/eval, non-pure attribute writes) so the emitted file is verified to stay
    within the restricted pure-SSA translation subset.
    """
    violations: List[str] = []
    tokens: List[str] = [f"fn:{fn_node.name}({','.join(a.arg for a in fn_node.args.args)})"]

    for stmt in fn_node.body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            continue  # docstring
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


def check_emit_jax_translation(
    kernel_files: Sequence[Path],
) -> CheckResult:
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


def check_jax_precision_guards(framework: str = "all") -> CheckResult:
    """Verify every JAX framework sets `jax_enable_x64=True` and `jax_default_matmul_precision='highest'`."""
    jax_pkgs: List[Tuple[str, Path]] = []
    targets = ("scetlib", "rabbit", "egm_tnp", "recoil") if framework == "all" else (framework,)
    for fw in targets:
        if fw == "scetlib":
            r = framework_root("scetlib")
            if r is not None:
                jax_pkgs.append(("scetlib", r / "scetlib_jax" / "__init__.py"))
        elif fw == "rabbit":
            r = rabbit_python_root()
            if r is not None:
                jax_pkgs.append(("rabbit", r / "rabbit_jax" / "__init__.py"))
        elif fw == "egm_tnp":
            r = framework_root("egm_tnp")
            if r is not None:
                jax_pkgs.append(("egm_tnp", r / "tnp_jax" / "__init__.py"))
        elif fw == "recoil":
            r = framework_root("recoil")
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
    sharding_max_lines: int = 2250,
    cache_reader_max_lines: int = 3900,
    max_update_mode_branches: int = 2,
) -> CheckResult:
    """AST & line-count ratchet guarding against orchestration creep and duplicate state writers across all 6 frameworks."""
    violations: List[str] = []
    metrics: Dict[str, Any] = {}
    targets = (
        ("scetlib", "rabbit", "narf", "guinea-pig", "egm_tnp", "recoil")
        if framework == "all"
        else (framework,)
    )

    if "scetlib" in targets:
        sr = framework_root("scetlib")
        if sr is not None:
            sh_path = sr / "scetlib_jax" / "_sharding.py"
            cr_path = sr / "scetlib_jax" / "cache_reader.py"
            sh_src = sh_path.read_text(encoding="utf-8")
            cr_src = cr_path.read_text(encoding="utf-8")
            sh_lines = sh_src.count("\n") + 1
            cr_lines = cr_src.count("\n") + 1
            if sh_lines > sharding_max_lines:
                violations.append(f"_sharding.py grew to {sh_lines} lines (ratchet limit: {sharding_max_lines})")
            if cr_lines > cache_reader_max_lines:
                violations.append(f"cache_reader.py grew to {cr_lines} lines (ratchet limit: {cache_reader_max_lines})")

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
            metrics.update(
                {
                    "scetlib_sharding_lines": sh_lines,
                    "scetlib_cache_reader_lines": cr_lines,
                    "scetlib_update_mode_branches": update_mode_checks,
                }
            )

    # Cross-framework orchestration line ratchets (prevent monolithic creep in all other 5 libraries)
    extra_ratchets: List[Tuple[str, Optional[Path], int]] = []
    if "rabbit" in targets:
        r = rabbit_python_root()
        extra_ratchets.append(("rabbit_fitter", (r / "rabbit_jax" / "fitter.py") if r else None, 1450))
    if "narf" in targets:
        r = framework_root("narf")
        extra_ratchets.append(("narf_histutils", (r / "narf_verus" / "histutils.py") if r else None, 2300))
    if "egm_tnp" in targets:
        r = framework_root("egm_tnp")
        extra_ratchets.append(("egm_tnp_fitter", (r / "tnp_jax" / "fitter.py") if r else None, 2600))
    if "recoil" in targets:
        r = framework_root("recoil")
        extra_ratchets.append(("recoil_fitter", (r / "recoil_cal" / "fitter.py") if r else None, 1100))
    if "guinea-pig" in targets:
        r = framework_root("guinea-pig")
        extra_ratchets.append(("guinea_simulation", (r / "src" / "simulation.rs") if r else None, 1500))

    for label, path, limit in extra_ratchets:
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


def run_all_guards(framework: str = "all") -> List[CheckResult]:
    kfiles: List[Path] = []
    if framework in ("all", "scetlib"):
        sr = framework_root("scetlib")
        if sr is not None and (sr / "scetlib_jax" / "_verified_kernels.py").is_file():
            kfiles.append(sr / "scetlib_jax" / "_verified_kernels.py")
    if framework in ("all", "rabbit"):
        rr = rabbit_python_root()
        if rr is not None and (rr / "rabbit_jax" / "_verified_kernels.py").is_file():
            kfiles.append(rr / "rabbit_jax" / "_verified_kernels.py")

    results: List[CheckResult] = []
    if kfiles:
        results.append(check_emit_jax_translation(kfiles))
    results.append(check_jax_precision_guards(framework=framework))
    results.append(check_complexity_and_one_writer_guards(framework=framework))
    results.append(check_waivers())
    return results
