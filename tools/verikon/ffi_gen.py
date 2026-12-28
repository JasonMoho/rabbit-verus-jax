"""Single-spec FFI code generator (`verus_ffi_gen`) for verified Rust HEP crates.

Reads a declarative JSON/TOML FFI specification (`verus/ffi_spec.toml`), verifies
every referenced target function against live `verus!{}` Rust sources (via
`hepqual.audit.rust_parse`), and emits three byte-checked artifacts from one source
of truth:
  1. Rust C-ABI shim module (`generated_ffi.rs`) with uniform null-pointer,
     length-overflow (`len > isize::MAX / size_of::<T>()`), and error-code checks.
  2. C/C++17 header (`*_generated_ffi.hpp`) with `extern "C"` declarations and
     `#[repr(C)]` struct mirrors (syntax-checked by `clang++ -std=c++17 -Werror`).
  3. Python `ctypes` bindings (`_generated_ffi.py`) with exact `argtypes`, `restype`,
     `ctypes.Structure` classes, and `bind_generated_symbols(lib)`.

Usage:
  python -m hepqual.ffi_gen --check [spec1.toml ...]
  python -m hepqual.ffi_gen --write [spec1.toml ...]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ModuleNotFoundError:  # pragma: no cover
        tomllib = None  # type: ignore[assignment]

from .audit.rust_parse import audit_directory
from .contracts import CheckResult
from .paths import repo_root

# ---------------------------------------------------------------------------
# Type Maps (Rust <-> C/C++17 <-> Python ctypes)
# ---------------------------------------------------------------------------

_SCALAR_MAP: Dict[str, Tuple[str, str, str]] = {
    # spec_type: (rust_type, c_type, ctypes_expr)
    "f64": ("f64", "double", "ctypes.c_double"),
    "f32": ("f32", "float", "ctypes.c_float"),
    "i32": ("i32", "int32_t", "ctypes.c_int32"),
    "u32": ("u32", "uint32_t", "ctypes.c_uint32"),
    "i64": ("i64", "int64_t", "ctypes.c_int64"),
    "u64": ("u64", "uint64_t", "ctypes.c_uint64"),
    "isize": ("isize", "intptr_t", "ctypes.c_ssize_t"),
    "usize": ("usize", "size_t", "ctypes.c_size_t"),
    "u8": ("u8", "uint8_t", "ctypes.c_uint8"),
    "i8": ("i8", "int8_t", "ctypes.c_int8"),
    "bool_i32": ("i32", "int32_t", "ctypes.c_int32"),
    "void": ("()", "void", "None"),
}


def _load_spec_file(spec_path: Path) -> Dict[str, Any]:
    raw = spec_path.read_text(encoding="utf-8")
    if spec_path.suffix == ".json":
        return json.loads(raw)
    if tomllib is not None:
        return tomllib.loads(raw)
    # Fallback: minimal TOML subset parser via toml package if installed
    import toml  # type: ignore[import-not-found]
    return toml.loads(raw)


def _spec_digest(spec_path: Path) -> str:
    return hashlib.sha256(spec_path.read_bytes()).hexdigest()[:16]


def _resolve_type(ty: str, struct_names: set[str]) -> Tuple[str, str, str]:
    if ty in _SCALAR_MAP:
        return _SCALAR_MAP[ty]
    if ty in struct_names:
        return (ty, ty, ty)
    raise ValueError(f"Unknown FFI type {ty!r} (not in scalars or declared structs)")


def _default_error_expr(ret_ty: str, err_val: Any) -> str:
    if err_val is not None:
        return str(err_val)
    if ret_ty in ("i32", "i64", "isize", "bool_i32"):
        return "-1"
    if ret_ty in ("u32", "u64", "usize", "u8"):
        return "0"
    if ret_ty == "f64":
        return "f64::NAN"
    if ret_ty == "f32":
        return "f32::NAN"
    if ret_ty == "void":
        return ""
    return ""


def _rust_return_wrap(call_expr: str, ret_mode: str, ret_ty: str, err_expr: str) -> str:
    if ret_mode == "direct":
        return call_expr
    if ret_mode == "bool_to_i32":
        return f"if {call_expr} {{ 1 }} else {{ 0 }}"
    if ret_mode == "as_i32":
        return f"({call_expr}) as i32"
    if ret_mode == "as_i64":
        return f"({call_expr}) as i64"
    if ret_mode == "as_u32":
        return f"({call_expr}) as u32"
    if ret_mode == "as_usize":
        return f"({call_expr}) as usize"
    if ret_mode == "option_usize_to_i64":
        return f"match {call_expr} {{ Some(v) => v as i64, None => {err_expr} }}"
    if ret_mode == "option_usize_to_isize":
        return f"match {call_expr} {{ Some(v) => v as isize, None => {err_expr} }}"
    if ret_mode == "option_f64":
        return f"match {call_expr} {{ Some(v) => v, None => {err_expr} }}"
    if ret_mode == "tuple2_to_out_ptrs":
        raise ValueError("tuple2_to_out_ptrs handled directly in function body generator")
    raise ValueError(f"Unknown return_mode {ret_mode!r}")


# ---------------------------------------------------------------------------
# Rust Source Signature Verification (Fail-Closed Against Live `verus!{}`)
# ---------------------------------------------------------------------------

def verify_spec_against_rust_src(spec_path: Path, spec: Dict[str, Any]) -> List[str]:
    """Verify every `rust_fn` referenced in `spec` exists inside `verus!{}` with matching arity."""
    errors: List[str] = []
    lib_cfg = spec.get("library", {})
    crate_dir = (spec_path.parent / lib_cfg.get("crate_dir", ".")).resolve()
    src_dir = crate_dir / "src" if (crate_dir / "src").is_dir() else crate_dir
    if not src_dir.is_dir():
        return [f"{spec_path}: crate src dir not found at {src_dir}"]

    audit = audit_directory(src_dir, collect_witnesses=False)
    # Build index: "module::fn_name" -> list of FnInfo, and bare "fn_name" -> list of FnInfo
    by_mod_fn: Dict[str, List[Any]] = {}
    by_bare_fn: Dict[str, List[Any]] = {}
    for fa in audit.rs_files:
        mod_stem = Path(fa.rel_path).stem
        for fn in fa.fns:
            if fn.mode != "exec":
                continue
            by_mod_fn.setdefault(f"{mod_stem}::{fn.short_name}", []).append(fn)
            by_bare_fn.setdefault(fn.short_name, []).append(fn)

    for fn_spec in spec.get("functions", []):
        cname = fn_spec["name"]
        rpath = fn_spec["rust_fn"]
        # Normalize crate::mod::fn -> mod::fn
        norm = rpath.removeprefix("crate::")
        candidates = by_mod_fn.get(norm)
        if not candidates and "::" not in norm:
            candidates = by_bare_fn.get(norm)
        if not candidates:
            errors.append(f"{cname}: target rust_fn `{rpath}` not found in {src_dir}")
            continue
        verified_cands = [c for c in candidates if c.in_verus and not c.has_external_body]
        if not verified_cands:
            errors.append(f"{cname}: target rust_fn `{rpath}` is NOT verified inside `verus!{{}}`")
            continue

        # Count expected Rust call arguments
        expected_arity = len(fn_spec.get("rust_args", []))
        if expected_arity == 0 and "rust_args" not in fn_spec:
            for p in fn_spec.get("params", []):
                kind = p.get("kind", "scalar")
                if kind in ("scalar", "in_ptr_scalar", "in_slice", "mut_slice",
                            "in_slice_shared_len", "mut_slice_shared_len",
                            "in_vec", "f64_to_bits"):
                    expected_arity += 1
                elif kind in ("out_ptr_scalar",):
                    # Out pointers are filled from tuple return unless pass_to_rust=true
                    if p.get("pass_to_rust", False):
                        expected_arity += 1

        # Parse parameter count from verified FnInfo signature
        matched_arity = False
        seen_arities: List[int] = []
        for cand in verified_cands:
            sig = cand.sig_pretty
            m = re.search(r"\(([^)]*)\)", sig, flags=re.S)
            if not m:
                continue
            inner = m.group(1).strip()
            if not inner:
                arity = 0
            else:
                # Split top-level commas (respecting <...> and (...) and [...])
                depth = 0
                parts = 1
                for ch in inner:
                    if ch in "<([":
                        depth += 1
                    elif ch in ">)]":
                        depth -= 1
                    elif ch == "," and depth == 0:
                        parts += 1
                # Handle trailing comma
                if inner.rstrip().endswith(","):
                    parts -= 1
                arity = parts
            seen_arities.append(arity)
            if arity == expected_arity:
                matched_arity = True
                break
        if not matched_arity:
            errors.append(
                f"{cname}: target rust_fn `{rpath}` arity mismatch (spec passes {expected_arity}, "
                f"verified Rust fn has {seen_arities})"
            )

    return errors


# ---------------------------------------------------------------------------
# Code Generators (Rust + C++17 .hpp + Python _generated_ffi.py)
# ---------------------------------------------------------------------------

def generate_rust(spec_path: Path, spec: Dict[str, Any]) -> str:
    lib_cfg = spec["library"]
    struct_specs = spec.get("structs", [])
    struct_names = {s["name"] for s in struct_specs}
    digest = _spec_digest(spec_path)

    lines: List[str] = [
        f"// AUTO-GENERATED by `hepqual.ffi_gen` from `{spec_path.name}` (sha256:{digest}).",
        "// DO NOT EDIT BY HAND — run `python -m hepqual.ffi_gen --write` to regenerate.",
        "// Byte-checked in CI by `hepqual guard --ffi-gen`.",
        "",
        "#![allow(unused_imports, dead_code, non_snake_case, clippy::missing_safety_doc)]",
        "",
        "use std::slice;",
    ]
    for imp in lib_cfg.get("rust_imports", []):
        lines.append(f"use {imp};")
    lines.append("")

    # Optional #[repr(C)] structs
    for st in struct_specs:
        if not st.get("emit_rust", False):
            continue
        lines.append("#[repr(C)]")
        lines.append("#[derive(Copy, Clone, Debug)]")
        lines.append(f"pub struct {st['name']} {{")
        for fld in st["fields"]:
            r_ty, _, _ = _resolve_type(fld["type"], struct_names)
            lines.append(f"    pub {fld['name']}: {r_ty},")
        lines.append("}")
        lines.append("")

    # Functions
    for fn_spec in spec.get("functions", []):
        cname = fn_spec["name"]
        rfn = fn_spec["rust_fn"]
        params = fn_spec.get("params", [])
        ret_ty = fn_spec.get("return_type", "i32")
        ret_mode = fn_spec.get("return_mode", "direct")
        r_ret, _, _ = _resolve_type(ret_ty, struct_names)
        err_expr = _default_error_expr(ret_ty, fn_spec.get("error_return"))

        c_params: List[str] = []
        setup_lines: List[str] = []
        call_args: List[str] = []
        out_ptrs: List[Tuple[str, str]] = []
        needs_unsafe = False

        for p in params:
            pname = p["name"]
            pkind = p.get("kind", "scalar")
            pty = p["type"]
            r_ty, _, _ = _resolve_type(pty, struct_names)

            if pkind == "scalar":
                c_params.append(f"{pname}: {r_ty}")
                if pty == "bool_i32":
                    call_args.append(f"{pname} != 0")
                else:
                    call_args.append(pname)
            elif pkind == "f64_to_bits":
                c_params.append(f"{pname}: f64")
                call_args.append(f"{pname}.to_bits()")
            elif pkind == "in_ptr_scalar":
                needs_unsafe = True
                c_params.append(f"{pname}: *const {r_ty}")
                setup_lines.append(f"    if {pname}.is_null() {{ return {err_expr}; }}")
                setup_lines.append(f"    let {pname}_val = unsafe {{ *{pname} }};")
                call_args.append(f"{pname}_val")
            elif pkind == "out_ptr_scalar":
                needs_unsafe = True
                c_params.append(f"{pname}: *mut {r_ty}")
                setup_lines.append(f"    if {pname}.is_null() {{ return {err_expr}; }}")
                out_ptrs.append((pname, r_ty))
                if p.get("pass_to_rust", False):
                    call_args.append(f"unsafe {{ &mut *{pname} }}")
            elif pkind == "in_slice":
                needs_unsafe = True
                len_name = p.get("len_name", f"{pname}_len")
                c_params.append(f"{pname}: *const {r_ty}")
                c_params.append(f"{len_name}: usize")
                setup_lines.append(
                    f"    if {len_name} > (isize::MAX as usize) / std::mem::size_of::<{r_ty}>() {{ return {err_expr}; }}"
                )
                allow_empty = p.get("allow_empty", True)
                if allow_empty:
                    setup_lines.append(
                        f"    let {pname}_sl: &[{r_ty}] = if {len_name} == 0 {{ &[] }} else if {pname}.is_null() {{ return {err_expr}; }} else {{ unsafe {{ slice::from_raw_parts({pname}, {len_name}) }} }};"
                    )
                else:
                    setup_lines.append(
                        f"    if {pname}.is_null() || {len_name} == 0 {{ return {err_expr}; }}"
                    )
                    setup_lines.append(
                        f"    let {pname}_sl: &[{r_ty}] = unsafe {{ slice::from_raw_parts({pname}, {len_name}) }};"
                    )
                call_args.append(f"{pname}_sl")
            elif pkind == "mut_slice":
                needs_unsafe = True
                len_name = p.get("len_name", f"{pname}_len")
                c_params.append(f"{pname}: *mut {r_ty}")
                c_params.append(f"{len_name}: usize")
                setup_lines.append(
                    f"    if {len_name} > (isize::MAX as usize) / std::mem::size_of::<{r_ty}>() {{ return {err_expr}; }}"
                )
                allow_empty = p.get("allow_empty", True)
                if allow_empty:
                    setup_lines.append(
                        f"    let {pname}_sl: &mut [{r_ty}] = if {len_name} == 0 {{ &mut [] }} else if {pname}.is_null() {{ return {err_expr}; }} else {{ unsafe {{ slice::from_raw_parts_mut({pname}, {len_name}) }} }};"
                    )
                else:
                    setup_lines.append(
                        f"    if {pname}.is_null() || {len_name} == 0 {{ return {err_expr}; }}"
                    )
                    setup_lines.append(
                        f"    let {pname}_sl: &mut [{r_ty}] = unsafe {{ slice::from_raw_parts_mut({pname}, {len_name}) }};"
                    )
                call_args.append(f"{pname}_sl")
            elif pkind == "in_slice_shared_len":
                needs_unsafe = True
                len_name = p["len_param"]
                c_params.append(f"{pname}: *const {r_ty}")
                setup_lines.append(
                    f"    if {len_name} > (isize::MAX as usize) / std::mem::size_of::<{r_ty}>() {{ return {err_expr}; }}"
                )
                setup_lines.append(
                    f"    let {pname}_sl: &[{r_ty}] = if {len_name} == 0 {{ &[] }} else if {pname}.is_null() {{ return {err_expr}; }} else {{ unsafe {{ slice::from_raw_parts({pname}, {len_name}) }} }};"
                )
                call_args.append(f"{pname}_sl")
            elif pkind == "mut_slice_shared_len":
                needs_unsafe = True
                len_name = p["len_param"]
                c_params.append(f"{pname}: *mut {r_ty}")
                setup_lines.append(
                    f"    if {len_name} > (isize::MAX as usize) / std::mem::size_of::<{r_ty}>() {{ return {err_expr}; }}"
                )
                setup_lines.append(
                    f"    let {pname}_sl: &mut [{r_ty}] = if {len_name} == 0 {{ &mut [] }} else if {pname}.is_null() {{ return {err_expr}; }} else {{ unsafe {{ slice::from_raw_parts_mut({pname}, {len_name}) }} }};"
                )
                call_args.append(f"{pname}_sl")
            elif pkind == "in_vec":
                needs_unsafe = True
                len_name = p.get("len_name", f"{pname}_len")
                c_params.append(f"{pname}: *const {r_ty}")
                c_params.append(f"{len_name}: usize")
                setup_lines.append(
                    f"    if {len_name} > (isize::MAX as usize) / std::mem::size_of::<{r_ty}>() {{ return {err_expr}; }}"
                )
                setup_lines.append(
                    f"    let {pname}_vec: Vec<{r_ty}> = if {len_name} == 0 {{ Vec::new() }} else if {pname}.is_null() {{ return {err_expr}; }} else {{ unsafe {{ slice::from_raw_parts({pname}, {len_name}) }}.to_vec() }};"
                )
                call_args.append(f"&{pname}_vec")
            else:
                raise ValueError(f"{cname}: unsupported param kind {pkind!r}")

        if "rust_args" in fn_spec:
            call_args = list(fn_spec["rust_args"])

        # Explicit ABI `unsafe` annotation when function accepts raw pointers
        explicit_unsafe = fn_spec.get("unsafe_extern", needs_unsafe)
        unsafe_kw = "unsafe " if explicit_unsafe else ""
        ret_sig = "" if ret_ty == "void" else f" -> {r_ret}"
        lines.append("#[no_mangle]")
        lines.append(f"pub {unsafe_kw}extern \"C\" fn {cname}({', '.join(c_params)}){ret_sig} {{")
        lines.extend(setup_lines)
        call_target = rfn
        if call_target.startswith("lib::"):
            call_target = "crate::" + call_target[len("lib::"):]
        elif call_target.startswith("io_lib::"):
            call_target = "crate::" + call_target[len("io_lib::"):]
        call_expr = f"{call_target}({', '.join(call_args)})"

        if ret_mode == "tuple2_to_out_ptrs":
            assert len(out_ptrs) == 2, f"{cname}: tuple2_to_out_ptrs requires 2 out_ptr_scalar params"
            p0, _ = out_ptrs[0]
            p1, _ = out_ptrs[1]
            lines.append(f"    let (_r0, _r1) = {call_expr};")
            lines.append(f"    unsafe {{ *{p0} = _r0; *{p1} = _r1; }}")
            if ret_ty != "void":
                lines.append("    0")
        elif ret_mode == "option_tuple2_to_out_ptrs":
            assert len(out_ptrs) == 2, f"{cname}: option_tuple2_to_out_ptrs requires 2 out_ptr_scalar params"
            p0, _ = out_ptrs[0]
            p1, _ = out_ptrs[1]
            lines.append(f"    match {call_expr} {{")
            lines.append(f"        Some((_r0, _r1)) => {{ unsafe {{ *{p0} = _r0; *{p1} = _r1; }} 0 }}")
            lines.append(f"        None => {err_expr},")
            lines.append("    }")
        else:
            wrapped = _rust_return_wrap(call_expr, ret_mode, ret_ty, err_expr)
            if ret_ty == "void":
                lines.append(f"    {wrapped};")
            else:
                lines.append(f"    {wrapped}")
        lines.append("}")
        lines.append("")

    return "\n".join(lines)


def generate_hpp(spec_path: Path, spec: Dict[str, Any]) -> str:
    lib_cfg = spec["library"]
    struct_specs = spec.get("structs", [])
    struct_names = {s["name"] for s in struct_specs}
    guard = lib_cfg.get("header_guard", f"{lib_cfg['name'].upper()}_GENERATED_FFI_HPP")
    digest = _spec_digest(spec_path)

    lines: List[str] = [
        f"// AUTO-GENERATED by `hepqual.ffi_gen` from `{spec_path.name}` (sha256:{digest}).",
        "// DO NOT EDIT BY HAND — run `python -m hepqual.ffi_gen --write` to regenerate.",
        f"#ifndef {guard}",
        f"#define {guard}",
        "",
        "#include <cstddef>",
        "#include <cstdint>",
        "",
        "#ifdef __cplusplus",
        'extern "C" {',
        "#endif",
        "",
    ]

    for st in struct_specs:
        lines.append(f"struct {st['name']} {{")
        for fld in st["fields"]:
            _, c_ty, _ = _resolve_type(fld["type"], struct_names)
            lines.append(f"    {c_ty} {fld['name']};")
        lines.append("};")
        lines.append("")

    for fn_spec in spec.get("functions", []):
        cname = fn_spec["name"]
        ret_ty = fn_spec.get("return_type", "i32")
        _, c_ret, _ = _resolve_type(ret_ty, struct_names)
        c_params: List[str] = []
        for p in fn_spec.get("params", []):
            pname = p["name"]
            pkind = p.get("kind", "scalar")
            _, c_ty, _ = _resolve_type(p["type"], struct_names)
            if pkind in ("scalar", "f64_to_bits"):
                c_params.append(f"{c_ty} {pname}")
            elif pkind == "in_ptr_scalar":
                c_params.append(f"const {c_ty}* {pname}")
            elif pkind == "out_ptr_scalar":
                c_params.append(f"{c_ty}* {pname}")
            elif pkind in ("in_slice", "in_vec"):
                len_name = p.get("len_name", f"{pname}_len")
                c_params.append(f"const {c_ty}* {pname}")
                c_params.append(f"size_t {len_name}")
            elif pkind == "mut_slice":
                len_name = p.get("len_name", f"{pname}_len")
                c_params.append(f"{c_ty}* {pname}")
                c_params.append(f"size_t {len_name}")
            elif pkind == "in_slice_shared_len":
                c_params.append(f"const {c_ty}* {pname}")
            elif pkind == "mut_slice_shared_len":
                c_params.append(f"{c_ty}* {pname}")
            else:
                raise ValueError(f"{cname}: unsupported param kind {pkind!r}")
        param_str = ", ".join(c_params) if c_params else "void"
        lines.append(f"{c_ret} {cname}({param_str});")

    lines.extend([
        "",
        "#ifdef __cplusplus",
        "} // extern \"C\"",
        "#endif",
        "",
        f"#endif // {guard}",
        "",
    ])
    return "\n".join(lines)


def generate_python(spec_path: Path, spec: Dict[str, Any]) -> str:
    lib_cfg = spec["library"]
    struct_specs = spec.get("structs", [])
    struct_names = {s["name"] for s in struct_specs}
    digest = _spec_digest(spec_path)

    lines: List[str] = [
        f'"""AUTO-GENERATED by `hepqual.ffi_gen` from `{spec_path.name}` (sha256:{digest}).',
        "",
        "DO NOT EDIT BY HAND — run `python -m hepqual.ffi_gen --write` to regenerate.",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        "import ctypes",
        "from typing import Any, List, Tuple",
        "",
        f'SPEC_SHA256 = "{digest}"',
        f'LIBRARY_NAME = "{lib_cfg["name"]}"',
        "",
    ]

    for st in struct_specs:
        lines.append(f"class {st['name']}(ctypes.Structure):")
        lines.append("    _fields_ = [")
        for fld in st["fields"]:
            _, _, py_ty = _resolve_type(fld["type"], struct_names)
            lines.append(f'        ("{fld["name"]}", {py_ty}),')
        lines.append("    ]")
        lines.append("")

    lines.append("GENERATED_SIGNATURES: List[Tuple[str, List[Any], Any]] = [")
    for fn_spec in spec.get("functions", []):
        cname = fn_spec["name"]
        ret_ty = fn_spec.get("return_type", "i32")
        _, _, py_ret = _resolve_type(ret_ty, struct_names)
        py_args: List[str] = []
        for p in fn_spec.get("params", []):
            pkind = p.get("kind", "scalar")
            _, _, py_ty = _resolve_type(p["type"], struct_names)
            if pkind in ("scalar", "f64_to_bits"):
                py_args.append(py_ty)
            elif pkind in ("in_ptr_scalar", "out_ptr_scalar", "in_slice_shared_len", "mut_slice_shared_len"):
                py_args.append(f"ctypes.POINTER({py_ty})")
            elif pkind in ("in_slice", "mut_slice", "in_vec"):
                py_args.append(f"ctypes.POINTER({py_ty})")
                py_args.append("ctypes.c_size_t")
            else:
                raise ValueError(f"{cname}: unsupported param kind {pkind!r}")
        lines.append(f'    ("{cname}", [{", ".join(py_args)}], {py_ret}),')
    lines.append("]")
    lines.append("")
    lines.append("GENERATED_SYMBOLS: Tuple[str, ...] = tuple(name for name, _, _ in GENERATED_SIGNATURES)")
    lines.append("")
    lines.append("")
    lines.append("def bind_generated_symbols(lib: ctypes.CDLL) -> None:")
    lines.append('    """Bind exact `argtypes` and `restype` for all single-spec generated C-ABI symbols."""')
    lines.append("    for name, argtypes, restype in GENERATED_SIGNATURES:")
    lines.append("        fn = getattr(lib, name)")
    lines.append("        fn.argtypes = argtypes")
    lines.append("        fn.restype = restype")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Discovery, Write, Check, C++17 Header Compile, and `nm` Symbol Verification
# ---------------------------------------------------------------------------

def discover_ffi_specs(root: Optional[Path] = None) -> List[Path]:
    base = (root or repo_root()).resolve()
    specs = sorted(base.glob("engine/**/verus/ffi_spec.toml"))
    return specs


def _resolve_outputs(spec_path: Path, spec: Dict[str, Any]) -> Tuple[Path, Path, Path]:
    lib_cfg = spec["library"]
    base = spec_path.parent
    rust_out = (base / lib_cfg["rust_out"]).resolve()
    hpp_out = (base / lib_cfg["hpp_out"]).resolve()
    py_out = (base / lib_cfg["py_out"]).resolve()
    return rust_out, hpp_out, py_out


def _check_hpp_syntax(hpp_path: Path) -> Optional[str]:
    cxx = "/usr/bin/clang++" if sys.platform == "darwin" and Path("/usr/bin/clang++").is_file() else (shutil.which("clang++") or shutil.which("g++"))
    if not cxx:
        return "No C++ compiler (clang++ or g++) available to syntax-check generated header"
    extra_flags: List[str] = []
    if sys.platform == "darwin" and shutil.which("xcrun"):
        sdk = subprocess.run(["xcrun", "--show-sdk-path"], capture_output=True, text=True)
        if sdk.returncode == 0 and sdk.stdout.strip():
            extra_flags.extend(["-isysroot", sdk.stdout.strip()])
    with tempfile.NamedTemporaryFile(suffix=".cpp", mode="w", delete=False) as tf:
        tf.write(f'#include "{hpp_path}"\nint main() {{ return 0; }}\n')
        cpp_file = Path(tf.name)
    try:
        res = subprocess.run(
            [cxx, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", *extra_flags, str(cpp_file)],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            return f"{hpp_path.name} C++17 syntax error:\n{res.stderr.strip()}"
        return None
    finally:
        cpp_file.unlink(missing_ok=True)


def _check_dylib_symbols(
    spec_path: Path,
    spec: Dict[str, Any],
    *,
    require_binary: bool = True,
) -> List[str]:
    lib_cfg = spec["library"]
    rel_dylib = lib_cfg.get("dylib_relpath")
    if not rel_dylib:
        return []
    cand = (spec_path.parent / rel_dylib).resolve()
    if not cand.exists():
        # Try Linux .so / macOS .dylib twin
        alt = cand.with_suffix(".so" if cand.suffix == ".dylib" else ".dylib")
        if alt.exists():
            cand = alt
        else:
            if not require_binary:
                return []
            return [
                f"{spec_path.name}: missing compiled native library (expected {cand} or {alt})"
            ]
    if sys.platform == "darwin":
        cmd = ["nm", "-gU", str(cand)]
    else:
        cmd = ["nm", "-D", "--defined-only", str(cand)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        return [f"nm failed on {cand}: {res.stderr.strip()}"]
    exported = res.stdout
    missing: List[str] = []
    for fn_spec in spec.get("functions", []):
        cname = fn_spec["name"]
        # macOS prefixes C symbols with `_`
        if f" _{cname}\n" not in exported and f" {cname}\n" not in exported:
            missing.append(f"{cand.name}: missing generated C-ABI symbol `{cname}`")
    return missing


def process_spec(
    spec_path: Path,
    *,
    write: bool = False,
    check_cpp: bool = True,
    check_nm: bool = True,
    require_binary: bool = True,
) -> Tuple[bool, List[str], int]:
    spec = _load_spec_file(spec_path)
    errors = verify_spec_against_rust_src(spec_path, spec)
    rust_out, hpp_out, py_out = _resolve_outputs(spec_path, spec)

    rust_code = generate_rust(spec_path, spec)
    hpp_code = generate_hpp(spec_path, spec)
    py_code = generate_python(spec_path, spec)

    if write:
        if errors:
            return False, errors, len(spec.get("functions", []))
        for out_path, content in [(rust_out, rust_code), (hpp_out, hpp_code), (py_out, py_code)]:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(content, encoding="utf-8")
    else:
        for out_path, expected in [(rust_out, rust_code), (hpp_out, hpp_code), (py_out, py_code)]:
            if not out_path.is_file():
                errors.append(f"Missing generated file {out_path} (run `python -m hepqual.ffi_gen --write`)")
            else:
                actual = out_path.read_text(encoding="utf-8")
                if actual != expected:
                    errors.append(f"Byte drift in generated file {out_path} (run `python -m hepqual.ffi_gen --write`)")

    if check_cpp and hpp_out.is_file():
        cpp_err = _check_hpp_syntax(hpp_out)
        if cpp_err:
            errors.append(cpp_err)

    if check_nm and not write:
        errors.extend(_check_dylib_symbols(spec_path, spec, require_binary=require_binary))

    return (len(errors) == 0), errors, len(spec.get("functions", []))


def run_ffi_gen_guard(
    specs: Optional[Sequence[Path]] = None,
    *,
    require_binary: bool = True,
) -> CheckResult:
    target_specs = list(specs) if specs is not None else discover_ffi_specs()
    if not target_specs:
        return CheckResult("verus_ffi_gen", "FAIL", "No ffi_spec.toml manifests found")
    total_syms = 0
    all_errors: List[str] = []
    checked_crates: List[str] = []
    for sp in target_specs:
        ok, errs, n_syms = process_spec(sp, write=False, check_cpp=True, check_nm=True, require_binary=require_binary)
        total_syms += n_syms
        checked_crates.append(f"{sp.parent.parent.name}({n_syms})")
        if not ok:
            all_errors.extend(errs)
    if all_errors:
        return CheckResult(
            "verus_ffi_gen",
            "FAIL",
            f"{len(all_errors)} FFI codegen violation(s): {all_errors[0]}",
            {"errors": all_errors[:15], "specs": [str(s) for s in target_specs]},
        )
    return CheckResult(
        "verus_ffi_gen",
        "PASS",
        f"Verified {total_syms} single-spec FFI symbols across {len(target_specs)} crate(s) ({', '.join(checked_crates)}) + C++17 headers + nm symbols",
        {"total_symbols": total_syms, "crates": checked_crates, "specs": [str(s.resolve()) for s in target_specs]},
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Single-spec Verus FFI codegen (`verus_ffi_gen`).")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="Generate and write Rust, C++17 .hpp, and Python _generated_ffi.py files.")
    mode.add_argument("--check", action="store_true", help="Byte-check generated files against specs, Verus source, C++17 compiler, and compiled dylibs.")
    parser.add_argument("--no-require-binary", action="store_true", help="Allow syntax-only check when compiled native dylib/so is absent.")
    parser.add_argument("specs", nargs="*", help="Optional explicit ffi_spec.toml path(s) (defaults to all discovered engine/**/verus/ffi_spec.toml).")
    args = parser.parse_args(argv)

    specs = [Path(s).resolve() for s in args.specs] if args.specs else discover_ffi_specs()
    if not specs:
        print("No ffi_spec.toml files found.", file=sys.stderr)
        return 1

    any_fail = False
    for sp in specs:
        ok, errs, n_syms = process_spec(
            sp,
            write=args.write,
            check_cpp=True,
            check_nm=not args.write,
            require_binary=not bool(args.no_require_binary),
        )
        tag = "WROTE" if args.write else ("PASS" if ok else "FAIL")
        print(f"[{tag}] {sp.relative_to(repo_root()) if sp.is_relative_to(repo_root()) else sp} ({n_syms} symbols)")
        if not ok:
            any_fail = True
            for e in errs:
                print(f"  ERROR: {e}", file=sys.stderr)
    return 1 if any_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
