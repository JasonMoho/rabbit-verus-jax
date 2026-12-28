"""Mechanical Branch/Line-Level Differential Parity Coverage Gate (`verikon.diff_coverage.v1`).

Prevents "Green-but-Wrong" over-trust (e.g. PR-07's untested `use_exp == True` branch)
by intersecting git-modified executable lines and branches with real parity execution
coverage artifacts (`llvm-cov export` JSON, `coverage.py` JSON, or universal LCOV `.info`).

Stdlib-only (zero external dependencies), fail-closed on malformed coverage files.
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import re
import subprocess
import sys
import tokenize
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

DIFF_COVERAGE_SCHEMA = "verikon.diff_coverage.v1"

EXECUTABLE_EXTS = frozenset({".rs", ".py", ".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".cu", ".cuh"})

_C_LIKE_EXTS = frozenset({".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".cu", ".cuh"})

_BINARY_REJECT_SOURCE_EXTS = frozenset({
    ".rs", ".py", ".c", ".cc", ".cpp", ".cxx", ".h", ".hpp",
    ".cu", ".cuh", ".lean", ".ptx", ".ll", ".metal", ".hip",
})

_NON_EXEC_PY_DELIMS = frozenset({
    "else:",
    "try:",
    "finally:",
    ")",
    "],",
    "]",
    "}",
    "),",
    "):",
    "]:",
    "},",
    "}:",
})

_NON_EXEC_PY_LINES = _NON_EXEC_PY_DELIMS | frozenset({'"""', "'''"})

# Whole-file Rust/C/C++ byte-class constants for stateful lexical analysis.
BYTE_WS = 0
BYTE_COMMENT = 1
BYTE_LITERAL = 2
BYTE_CODE = 3

_RUST_LONE_BRACE_TOKENS = frozenset({b"{", b"}", b"};"})


def _split_lf_lines(text: str) -> List[str]:
    """Split text strictly on LF (`\\n`), stripping a single trailing CR (`\\r`).

    Unlike `str.splitlines()`, does NOT split on form feed (`\\x0c`), vertical tab,
    or Unicode line separators (`U+2028`/`U+2029`), matching `git diff` and `rustc`.
    """
    if not text:
        return []
    parts = text.split("\n")
    if parts and parts[-1] == "":
        parts.pop()
    return [ln[:-1] if ln.endswith("\r") else ln for ln in parts]

_HUNK_RE = re.compile(r"^@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_BINARY_FILES_RE = re.compile(r"^Binary files (.+) and (.+) differ$")


class DiffCoverageError(ValueError):
    """Raised fail-closed when a coverage artifact or git diff cannot be parsed."""


def _canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def _as_int(val: Any, *, field: str, allow_negative: bool = False) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise DiffCoverageError(f"Expected integer for {field}, got {type(val).__name__}")
    if not allow_negative and val < 0:
        raise DiffCoverageError(f"Expected non-negative integer for {field}, got {val}")
    return int(val)


def _as_bool_flag(val: Any, *, field: str) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, int) and val in (0, 1):
        return bool(val)
    raise DiffCoverageError(f"Expected boolean flag for {field}, got {val!r}")


def _load_json_input(path_or_dict: Union[Path, str, Mapping[str, Any]], *, label: str) -> Mapping[str, Any]:
    if isinstance(path_or_dict, Mapping):
        return path_or_dict
    if isinstance(path_or_dict, (Path, str)):
        p = Path(path_or_dict)
        if not p.is_file():
            raise DiffCoverageError(f"{label} file not found: {p}")
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise DiffCoverageError(f"Malformed JSON in {label} ({p}): {exc}") from exc
        if not isinstance(raw, Mapping):
            raise DiffCoverageError(f"{label} root must be a JSON object ({p})")
        return raw
    raise DiffCoverageError(f"{label} expects a file path or mapping, got {type(path_or_dict).__name__}")


def parse_llvm_cov_json(
    path_or_dict: Union[Path, str, Mapping[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """Parse `llvm-cov export` JSON (`data[*].files[*].segments` / `branches` / `summary`).

    Returns `{filename: {"lines": {line: hits}, "branches": [(line, col, hits), ...]}}`.
    Fails closed (`DiffCoverageError`) on malformed structures.
    """
    obj = _load_json_input(path_or_dict, label="llvm-cov JSON")
    data = obj.get("data")
    if not isinstance(data, list) or len(data) == 0:
        raise DiffCoverageError("llvm-cov JSON missing non-empty 'data' list")

    merged: Dict[str, Dict[str, Any]] = {}

    for d_idx, entry in enumerate(data):
        if not isinstance(entry, Mapping):
            raise DiffCoverageError(f"llvm-cov data[{d_idx}] must be an object")
        files = entry.get("files")
        if not isinstance(files, list):
            raise DiffCoverageError(f"llvm-cov data[{d_idx}] missing 'files' list")

        for f_idx, fobj in enumerate(files):
            if not isinstance(fobj, Mapping):
                raise DiffCoverageError(f"llvm-cov data[{d_idx}].files[{f_idx}] must be an object")
            fname = fobj.get("filename")
            if not isinstance(fname, str) or not fname.strip():
                raise DiffCoverageError(f"llvm-cov data[{d_idx}].files[{f_idx}] missing valid 'filename'")
            if "summary" in fobj and not isinstance(fobj["summary"], Mapping):
                raise DiffCoverageError(f"llvm-cov '{fname}' has non-object 'summary'")

            segments = fobj.get("segments")
            if segments is not None and not isinstance(segments, list):
                raise DiffCoverageError(f"llvm-cov '{fname}' has non-list 'segments'")
            branches_raw = fobj.get("branches")
            if branches_raw is not None and not isinstance(branches_raw, list):
                raise DiffCoverageError(f"llvm-cov '{fname}' has non-list 'branches'")

            if segments is None and branches_raw is None and "summary" not in fobj:
                raise DiffCoverageError(f"llvm-cov '{fname}' missing 'segments', 'branches', and 'summary'")

            entry_lines: Dict[int, int] = {}
            if segments is not None:
                parsed_segs: List[Tuple[int, int, int, bool, bool]] = []
                for s_idx, seg in enumerate(segments):
                    if not isinstance(seg, (list, tuple)) or len(seg) < 5:
                        raise DiffCoverageError(
                            f"llvm-cov '{fname}' malformed segment[{s_idx}]: expected >=5 elements"
                        )
                    ln = _as_int(seg[0], field=f"{fname}.segments[{s_idx}].line")
                    col = _as_int(seg[1], field=f"{fname}.segments[{s_idx}].col")
                    cnt = _as_int(seg[2], field=f"{fname}.segments[{s_idx}].count")
                    has_cnt = _as_bool_flag(seg[3], field=f"{fname}.segments[{s_idx}].hasCount")
                    _as_bool_flag(seg[4], field=f"{fname}.segments[{s_idx}].isRegionEntry")
                    is_gap = _as_bool_flag(seg[5], field=f"{fname}.segments[{s_idx}].isGap") if len(seg) >= 6 else False
                    if ln < 1:
                        raise DiffCoverageError(f"llvm-cov '{fname}' segment[{s_idx}] has invalid line {ln}")
                    parsed_segs.append((ln, col, cnt, has_cnt, is_gap))

                for i, (ln, _col, cnt, has_cnt, is_gap) in enumerate(parsed_segs):
                    if not has_cnt or is_gap:
                        continue
                    if i + 1 < len(parsed_segs):
                        next_ln, next_col = parsed_segs[i + 1][0], parsed_segs[i + 1][1]
                        if next_ln < ln:
                            end_ln = ln
                        elif next_ln > ln and next_col <= 1:
                            end_ln = next_ln - 1
                        else:
                            end_ln = next_ln
                    else:
                        end_ln = ln
                    for cur_ln in range(ln, max(ln, end_ln) + 1):
                        prev = entry_lines.get(cur_ln)
                        entry_lines[cur_ln] = cnt if prev is None else max(prev, cnt)

            entry_branches: List[Tuple[int, int, int]] = []
            if branches_raw is not None:
                for b_idx, br in enumerate(branches_raw):
                    if isinstance(br, (list, tuple)):
                        if len(br) >= 6:
                            # LLVM standard branch region:
                            # [line_start, col_start, line_end, col_end, exec_count, false_exec_count, ...]
                            b_ln = _as_int(br[0], field=f"{fname}.branches[{b_idx}].line")
                            b_col = _as_int(br[1], field=f"{fname}.branches[{b_idx}].col")
                            true_hits = _as_int(br[4], field=f"{fname}.branches[{b_idx}].true_hits")
                            false_hits = _as_int(br[5], field=f"{fname}.branches[{b_idx}].false_hits")
                            entry_branches.append((b_ln, b_col, true_hits))
                            entry_branches.append((b_ln, b_col, false_hits))
                        elif len(br) == 3:
                            b_ln = _as_int(br[0], field=f"{fname}.branches[{b_idx}].line")
                            b_col = _as_int(br[1], field=f"{fname}.branches[{b_idx}].col")
                            hits = _as_int(br[2], field=f"{fname}.branches[{b_idx}].hits")
                            entry_branches.append((b_ln, b_col, hits))
                        else:
                            raise DiffCoverageError(
                                f"llvm-cov '{fname}' malformed branches[{b_idx}]: expected 3 or >=6 elements"
                            )
                    elif isinstance(br, Mapping):
                        if "line" not in br:
                            raise DiffCoverageError(f"llvm-cov '{fname}' branches[{b_idx}] missing 'line'")
                        b_ln = _as_int(br["line"], field=f"{fname}.branches[{b_idx}].line")
                        b_col = _as_int(br.get("col", br.get("column", 0)), field=f"{fname}.branches[{b_idx}].col")
                        if "execution_count" in br and "false_execution_count" in br:
                            entry_branches.append((b_ln, b_col, _as_int(br["execution_count"], field="execution_count")))
                            entry_branches.append((b_ln, b_col, _as_int(br["false_execution_count"], field="false_execution_count")))
                        elif "hits" in br or "count" in br or "execution_count" in br:
                            raw_h = br.get("hits", br.get("count", br.get("execution_count")))
                            entry_branches.append((b_ln, b_col, _as_int(raw_h, field="hits")))
                        else:
                            raise DiffCoverageError(f"llvm-cov '{fname}' branches[{b_idx}] missing hit count")
                    else:
                        raise DiffCoverageError(f"llvm-cov '{fname}' branches[{b_idx}] has invalid type")

            if fname not in merged:
                merged[fname] = {"lines": dict(entry_lines), "branches": list(entry_branches), "format": "llvm-cov"}
            else:
                tgt_lines = merged[fname]["lines"]
                for k_ln, v_hits in entry_lines.items():
                    tgt_lines[k_ln] = tgt_lines.get(k_ln, 0) + v_hits
                merged[fname]["branches"] = _merge_branch_lists(merged[fname]["branches"], entry_branches)

    return merged


def parse_coverage_py_json(
    path_or_dict: Union[Path, str, Mapping[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """Parse `coverage json` (`files[path].executed_lines`, `missing_lines`, `executed_branches`, `missing_branches`).

    Returns `{filename: {"lines": {line: 1|0}, "branches": [(from_line, to_line, 1|0), ...], "missing_branches": [...]}}`.
    Fails closed (`DiffCoverageError`) on malformed structures.
    """
    obj = _load_json_input(path_or_dict, label="coverage.py JSON")
    files = obj.get("files")
    if not isinstance(files, Mapping):
        raise DiffCoverageError("coverage.py JSON missing 'files' object")

    out: Dict[str, Dict[str, Any]] = {}
    for fname, fobj in files.items():
        if not isinstance(fname, str) or not fname.strip():
            raise DiffCoverageError("coverage.py JSON contains empty filename key")
        if not isinstance(fobj, Mapping):
            raise DiffCoverageError(f"coverage.py JSON files['{fname}'] must be an object")
        if "executed_lines" not in fobj and "missing_lines" not in fobj:
            raise DiffCoverageError(
                f"coverage.py JSON files['{fname}'] missing both 'executed_lines' and 'missing_lines'"
            )

        exec_raw = fobj.get("executed_lines", [])
        miss_raw = fobj.get("missing_lines", [])
        if not isinstance(exec_raw, list) or not isinstance(miss_raw, list):
            raise DiffCoverageError(
                f"coverage.py JSON files['{fname}'] 'executed_lines'/'missing_lines' must be lists"
            )

        lines: Dict[int, int] = {}
        for ln in miss_raw:
            ln_i = _as_int(ln, field=f"{fname}.missing_lines")
            if ln_i < 1:
                raise DiffCoverageError(f"coverage.py JSON '{fname}' invalid line {ln_i}")
            lines[ln_i] = 0
        for ln in exec_raw:
            ln_i = _as_int(ln, field=f"{fname}.executed_lines")
            if ln_i < 1:
                raise DiffCoverageError(f"coverage.py JSON '{fname}' invalid line {ln_i}")
            lines[ln_i] = 1

        exec_br_raw = fobj.get("executed_branches", [])
        miss_br_raw = fobj.get("missing_branches", [])
        if not isinstance(exec_br_raw, list) or not isinstance(miss_br_raw, list):
            raise DiffCoverageError(
                f"coverage.py JSON files['{fname}'] 'executed_branches'/'missing_branches' must be lists"
            )

        branches: List[Tuple[int, int, int]] = []
        missing_branches: List[Tuple[int, int]] = []
        for idx, br in enumerate(exec_br_raw):
            if not isinstance(br, (list, tuple)) or len(br) != 2:
                raise DiffCoverageError(f"coverage.py JSON '{fname}' malformed executed_branches[{idx}]")
            src = _as_int(br[0], field=f"{fname}.executed_branches[{idx}][0]")
            dst = _as_int(br[1], field=f"{fname}.executed_branches[{idx}][1]", allow_negative=True)
            branches.append((src, dst, 1))
        for idx, br in enumerate(miss_br_raw):
            if not isinstance(br, (list, tuple)) or len(br) != 2:
                raise DiffCoverageError(f"coverage.py JSON '{fname}' malformed missing_branches[{idx}]")
            src = _as_int(br[0], field=f"{fname}.missing_branches[{idx}][0]")
            dst = _as_int(br[1], field=f"{fname}.missing_branches[{idx}][1]", allow_negative=True)
            branches.append((src, dst, 0))
            missing_branches.append((src, dst))

        out[fname] = {
            "lines": lines,
            "branches": branches,
            "missing_branches": missing_branches,
            "format": "coverage.py",
        }

    return out


def parse_lcov_info(path_or_text: Union[Path, str]) -> Dict[str, Dict[str, Any]]:
    """Parse universal LCOV (`SF:`, `DA:<line>,<hits>`, `BRDA:<line>,<block>,<branch>,<taken>`).

    Returns `{filename: {"lines": {line: hits}, "branches": [(line, "block:branch", hits), ...]}}`.
    Fails closed (`DiffCoverageError`) on malformed LCOV content.
    """
    if isinstance(path_or_text, Path):
        if not path_or_text.is_file():
            raise DiffCoverageError(f"LCOV file not found: {path_or_text}")
        text = path_or_text.read_text(encoding="utf-8")
    elif isinstance(path_or_text, str):
        if "\n" not in path_or_text and not path_or_text.startswith(("TN:", "SF:")):
            cand = Path(path_or_text)
            if cand.is_file():
                text = cand.read_text(encoding="utf-8")
            else:
                text = path_or_text
        else:
            text = path_or_text
    else:
        raise DiffCoverageError(f"parse_lcov_info expects Path or str, got {type(path_or_text).__name__}")

    if not text.strip():
        raise DiffCoverageError("LCOV input is empty")

    _ALLOWED_PREFIXES = ("TN:", "FN:", "FNDA:", "FNF:", "FNH:", "LF:", "LH:", "BRF:", "BRH:")

    files_lines: Dict[str, Dict[int, int]] = {}
    files_br_map: Dict[str, Dict[Tuple[int, str], int]] = {}
    current_file: Optional[str] = None
    seen_sf = False

    for lineno, raw_line in enumerate(_split_lf_lines(text), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if line == "end_of_record":
            current_file = None
            continue
        if line.startswith("SF:"):
            sf_path = line[3:].strip()
            if not sf_path:
                raise DiffCoverageError(f"LCOV line {lineno}: empty SF: path")
            current_file = sf_path
            seen_sf = True
            files_lines.setdefault(current_file, {})
            files_br_map.setdefault(current_file, {})
            continue
        if line.startswith("DA:"):
            if current_file is None:
                raise DiffCoverageError(f"LCOV line {lineno}: DA: appeared before SF:")
            parts = line[3:].split(",")
            if len(parts) < 2:
                raise DiffCoverageError(f"LCOV line {lineno}: malformed DA record '{line}'")
            try:
                ln_i = int(parts[0].strip())
                hits_i = int(parts[1].strip())
            except ValueError as exc:
                raise DiffCoverageError(f"LCOV line {lineno}: non-integer DA values in '{line}'") from exc
            if ln_i < 1 or hits_i < 0:
                raise DiffCoverageError(f"LCOV line {lineno}: invalid DA values in '{line}'")
            fl = files_lines[current_file]
            fl[ln_i] = fl.get(ln_i, 0) + hits_i
            continue
        if line.startswith("BRDA:"):
            if current_file is None:
                raise DiffCoverageError(f"LCOV line {lineno}: BRDA: appeared before SF:")
            parts = line[5:].split(",")
            if len(parts) != 4:
                raise DiffCoverageError(f"LCOV line {lineno}: malformed BRDA record '{line}'")
            try:
                ln_i = int(parts[0].strip())
            except ValueError as exc:
                raise DiffCoverageError(f"LCOV line {lineno}: non-integer BRDA line in '{line}'") from exc
            block = parts[1].strip()
            branch = parts[2].strip()
            taken_raw = parts[3].strip()
            if taken_raw == "-":
                hits_i = 0
            else:
                try:
                    hits_i = int(taken_raw)
                except ValueError as exc:
                    raise DiffCoverageError(f"LCOV line {lineno}: invalid BRDA taken count in '{line}'") from exc
            if ln_i < 1 or hits_i < 0:
                raise DiffCoverageError(f"LCOV line {lineno}: invalid BRDA values in '{line}'")
            bkey = (ln_i, f"{block}:{branch}")
            fb = files_br_map[current_file]
            fb[bkey] = fb.get(bkey, 0) + hits_i
            continue
        if line.startswith(_ALLOWED_PREFIXES):
            continue
        raise DiffCoverageError(f"LCOV line {lineno}: unrecognized record '{line[:80]}'")

    if not seen_sf:
        raise DiffCoverageError("LCOV input contains no SF: file records")

    out: Dict[str, Dict[str, Any]] = {}
    for fname in files_lines:
        br_list = [
            (ln_i, bid, hits_i)
            for (ln_i, bid), hits_i in sorted(files_br_map[fname].items(), key=lambda kv: (kv[0][0], kv[0][1]))
        ]
        out[fname] = {
            "lines": files_lines[fname],
            "branches": br_list,
            "format": "lcov",
        }
    return out


def _merge_branch_lists(
    existing: Sequence[Tuple[int, Any, int]],
    incoming: Sequence[Tuple[int, Any, int]],
) -> List[Tuple[int, Any, int]]:
    """Merge branch hit lists while preserving distinct outcomes sharing `(line, id)` (e.g. LLVM true/false)."""
    def _indexed(items: Sequence[Tuple[int, Any, int]]) -> Dict[Tuple[int, Any, int], int]:
        counts: Dict[Tuple[int, Any], int] = {}
        out_m: Dict[Tuple[int, Any, int], int] = {}
        for ln, bid, hits in items:
            occ = counts.get((ln, bid), 0)
            counts[(ln, bid)] = occ + 1
            out_m[(ln, bid, occ)] = hits
        return out_m

    m1 = _indexed(existing)
    m2 = _indexed(incoming)
    all_keys = list(dict.fromkeys([*m1.keys(), *m2.keys()]))
    return [(ln, bid, m1.get((ln, bid, occ), 0) + m2.get((ln, bid, occ), 0)) for (ln, bid, occ) in all_keys]


def _normalize_cov_path(raw_path: str, repo: Optional[Path]) -> str:
    clean = raw_path.replace("\\", "/").strip()
    if repo is not None:
        repo_res = repo.resolve()
        cand = Path(clean)
        if cand.is_absolute():
            for base_r, target_p in ((repo_res, cand.resolve()), (repo, cand)):
                try:
                    return target_p.relative_to(base_r).as_posix()
                except ValueError:
                    pass
        else:
            while clean.startswith("./"):
                clean = clean[2:]
            try:
                resolved = (repo_res / clean).resolve()
                return resolved.relative_to(repo_res).as_posix()
            except ValueError:
                return clean
    while clean.startswith("./"):
        clean = clean[2:]
    return clean


def load_coverage_artifact(
    path: Union[Path, str],
    *,
    repo: Optional[Path] = None,
) -> Dict[str, Dict[str, Any]]:
    """Auto-detect coverage format (`.info`/`.lcov`, `llvm-cov` JSON, `coverage.py` JSON) and normalize paths."""
    p = Path(path)
    if not p.is_file():
        raise DiffCoverageError(f"Coverage artifact not found: {p}")

    suffix = p.suffix.lower()
    if suffix in (".info", ".lcov"):
        raw_map = parse_lcov_info(p)
    elif suffix == ".json":
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            raise DiffCoverageError(f"Malformed JSON in coverage artifact {p}: {exc}") from exc
        if not isinstance(obj, Mapping):
            raise DiffCoverageError(f"Coverage JSON root must be an object: {p}")
        if "data" in obj:
            raw_map = parse_llvm_cov_json(obj)
        elif "files" in obj:
            raw_map = parse_coverage_py_json(obj)
        else:
            raise DiffCoverageError(
                f"Unrecognized JSON coverage format in {p} (expected 'data' for llvm-cov or 'files' for coverage.py)"
            )
    else:
        txt = p.read_text(encoding="utf-8")
        stripped = txt.lstrip()
        if stripped.startswith("{"):
            try:
                obj = json.loads(txt)
            except Exception as exc:
                raise DiffCoverageError(f"Malformed JSON in coverage artifact {p}: {exc}") from exc
            if not isinstance(obj, Mapping):
                raise DiffCoverageError(f"Coverage JSON root must be an object: {p}")
            if "data" in obj:
                raw_map = parse_llvm_cov_json(obj)
            elif "files" in obj:
                raw_map = parse_coverage_py_json(obj)
            else:
                raise DiffCoverageError(f"Unrecognized JSON coverage format in {p}")
        else:
            raw_map = parse_lcov_info(txt)

    norm_map: Dict[str, Dict[str, Any]] = {}
    for raw_fname, fcov in raw_map.items():
        norm_name = _normalize_cov_path(raw_fname, repo)
        if norm_name not in norm_map:
            norm_map[norm_name] = {
                "lines": dict(fcov.get("lines") or {}),
                "branches": list(fcov.get("branches") or []),
                "format": fcov.get("format", "unknown"),
            }
            if "missing_branches" in fcov:
                norm_map[norm_name]["missing_branches"] = list(fcov["missing_branches"])
        else:
            dst_lines = norm_map[norm_name]["lines"]
            for ln, hits in (fcov.get("lines") or {}).items():
                dst_lines[ln] = dst_lines.get(ln, 0) + hits
            norm_map[norm_name]["branches"] = _merge_branch_lists(
                norm_map[norm_name]["branches"],
                fcov.get("branches") or [],
            )
    return norm_map


def _git_show_text(repo: Path, rev: str, rel_path: str) -> Optional[str]:
    if rev == "WORKTREE":
        p = repo / rel_path
        return p.read_bytes().decode("utf-8", errors="replace") if p.is_file() else None
    proc = subprocess.run(
        ["git", "-C", str(repo), "show", f"{rev}:{rel_path}"],
        capture_output=True,
        check=False,
    )
    return proc.stdout.decode("utf-8", errors="replace") if proc.returncode == 0 else None


def _python_docstring_lines(source: str) -> Set[int]:
    """Return 1-indexed line numbers belonging strictly to Python module/class/function docstrings."""
    doc_lines: Set[int] = set()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return doc_lines
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", None)
            if body and isinstance(body[0], ast.Expr):
                val = body[0].value
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    start = getattr(body[0], "lineno", None)
                    end = getattr(body[0], "end_lineno", start)
                    if start is not None and end is not None:
                        doc_lines.update(range(start, end + 1))
    return doc_lines


def _is_rust_ident_byte(b: int) -> bool:
    return (
        (65 <= b <= 90)      # A-Z
        or (97 <= b <= 122)  # a-z
        or (48 <= b <= 57)   # 0-9
        or b == 95           # _
        or b >= 0x80
    )


def _is_hex_byte(b: int) -> bool:
    return (48 <= b <= 57) or (65 <= b <= 70) or (97 <= b <= 102)


def _match_rust_char_literal(data: bytes, start: int) -> Optional[int]:
    """If `data[start:]` begins a valid Rust char/byte literal `'...'`, return index after closing `'`.

    Returns `None` for lifetimes/labels such as `'a`, `'static`, or `'_`.
    """
    n = len(data)
    if start >= n or data[start] != 39:  # '\''
        return None
    if start + 1 >= n:
        return None
    b1 = data[start + 1]
    if b1 == 92:  # '\\' escape sequence
        if start + 2 >= n:
            return None
        esc = data[start + 2]
        if esc in (110, 114, 116, 48, 39, 34, 92):  # n r t 0 ' " \
            if start + 3 < n and data[start + 3] == 39:
                return start + 4
            return None
        if esc == 120:  # \xHH
            if (
                start + 5 < n
                and _is_hex_byte(data[start + 3])
                and _is_hex_byte(data[start + 4])
                and data[start + 5] == 39
            ):
                return start + 6
            return None
        if esc == 117 and start + 3 < n and data[start + 3] == 123:  # \u{...}
            j = start + 4
            digits = 0
            while j < n:
                bj = data[j]
                if bj == 125:  # '}'
                    if digits > 0 and j + 1 < n and data[j + 1] == 39:
                        return j + 2
                    return None
                if _is_hex_byte(bj):
                    digits += 1
                elif bj != 95:  # '_'
                    return None
                j += 1
            return None
        return None
    if b1 in (39, 10, 13):  # '', newline, CR
        return None
    # Single UTF-8 scalar followed immediately by '\''
    if b1 < 0x80:
        ulen = 1
    elif 0xC0 <= b1 <= 0xDF:
        ulen = 2
    elif 0xE0 <= b1 <= 0xEF:
        ulen = 3
    elif 0xF0 <= b1 <= 0xF7:
        ulen = 4
    else:
        return None
    end_ch = start + 1 + ulen
    if end_ch < n and data[end_ch] == 39:
        return end_ch + 1
    return None


def _is_rust_ident_start_byte(b: int) -> bool:
    return (65 <= b <= 90) or (97 <= b <= 122) or b == 95 or b >= 0x80


def _rust_ws_len_bytes(data: bytes, idx: int) -> int:
    """Return byte length of a Rust whitespace scalar at `data[idx:]`, or 0 if not whitespace.

    Covers Rust's full `Pattern_White_Space` set (`\\t`, `\\n`, `\\x0b`, `\\x0c`, `\\r`, ` `,
    `U+0085`, `U+200E`, `U+200F`, `U+2028`, `U+2029`) as well as Unicode `str.isspace()`.
    """
    n = len(data)
    if idx >= n:
        return 0
    b = data[idx]
    if b in (9, 10, 11, 12, 13, 32):
        return 1
    if b < 0x80:
        return 0
    if b == 0xC2 and idx + 1 < n and data[idx + 1] == 0x85:  # U+0085
        return 2
    if b == 0xE2 and idx + 2 < n and data[idx + 1] == 0x80 and data[idx + 2] in (0x8E, 0x8F, 0xA8, 0xA9):
        return 3
    # Check general Unicode whitespace (e.g. U+00A0, U+3000) without splitting invalid UTF-8
    if 0xC0 <= b <= 0xDF:
        ulen = 2
    elif 0xE0 <= b <= 0xEF:
        ulen = 3
    elif 0xF0 <= b <= 0xF7:
        ulen = 4
    else:
        return 0
    if idx + ulen <= n:
        try:
            ch = data[idx:idx + ulen].decode("utf-8")
            if ch.isspace():
                return ulen
        except UnicodeDecodeError:
            return 0
    return 0


def _skip_rust_ws_and_comments_bytes(data: bytes, j: int) -> int:
    """Advance `j` past Rust full whitespace and `//` / nested `/* ... */` comments."""
    n = len(data)
    while j < n:
        wlen = _rust_ws_len_bytes(data, j)
        if wlen > 0:
            j += wlen
            continue
        if data[j] == 47 and j + 1 < n and data[j + 1] == 47:  # '//'
            j += 2
            while j < n and data[j] != 10:
                j += 1
            continue
        if data[j] == 47 and j + 1 < n and data[j + 1] == 42:  # '/*'
            j += 2
            depth = 1
            while j < n and depth > 0:
                if data[j] == 47 and j + 1 < n and data[j + 1] == 42:
                    depth += 1
                    j += 2
                elif data[j] == 42 and j + 1 < n and data[j + 1] == 47:
                    depth -= 1
                    j += 2
                else:
                    j += 1
            continue
        break
    return j


def _consume_rust_literal_suffix_bytes(data: bytes, classes: bytearray, i: int) -> int:
    """Consume any contiguous Rust identifier suffix immediately after a closing literal."""
    n = len(data)
    while i < n and _rust_ws_len_bytes(data, i) == 0 and _is_rust_ident_byte(data[i]):
        classes[i] = BYTE_LITERAL
        i += 1
    return i


def _lex_rust_byte_classes_ext(
    source: Union[str, bytes],
) -> Tuple[bytes, bytearray, Dict[int, bool], Optional[int], bool, bool]:
    """Internal stateful Rust lexer returning `(data, classes, line_started_in_literal, unclosed_block_start_line, has_shebang, has_unclosed_literal)`."""
    data = source.encode("utf-8") if isinstance(source, str) else bytes(source)
    n = len(data)
    classes = bytearray(n)  # initialized to BYTE_WS (0)
    line_started_in_literal: Dict[int, bool] = {1: False}
    unclosed_block_start_line: Optional[int] = None
    has_shebang = False
    has_unclosed_literal = False

    cur_line = 1
    i = 0

    # Optional UTF-8 BOM (U+FEFF)
    if data.startswith(b"\xef\xbb\xbf"):
        classes[0] = BYTE_WS
        classes[1] = BYTE_WS
        classes[2] = BYTE_WS
        i = 3

    # Strict Rust initial shebang rule: `#!` NOT immediately followed by `[` (`#![`).
    # NEVER skip doc comments (`/** a */`) or Unicode spaces (`U+00A0`, `U+3000`) looking for `[`!
    if i + 1 < n and data[i] == 35 and data[i + 1] == 33:  # '#!'
        if not (i + 2 < n and data[i + 2] == 91):  # NOT immediately '['
            has_shebang = True
            while i < n and data[i] != 10:
                classes[i] = BYTE_COMMENT
                i += 1

    while i < n:
        b = data[i]

        # LF ends current line
        if b == 10:  # '\n'
            classes[i] = BYTE_WS
            cur_line += 1
            line_started_in_literal[cur_line] = False
            i += 1
            continue

        # Non-LF Rust full whitespace (ASCII + Pattern_White_Space + Unicode isspace)
        wlen = _rust_ws_len_bytes(data, i)
        if wlen > 0:
            for k in range(i, i + wlen):
                classes[k] = BYTE_WS
            i += wlen
            continue

        # Line comment `//...`
        if b == 47 and i + 1 < n and data[i + 1] == 47:
            classes[i] = BYTE_COMMENT
            classes[i + 1] = BYTE_COMMENT
            i += 2
            while i < n and data[i] != 10:
                classes[i] = BYTE_COMMENT
                i += 1
            continue

        # Nested block comment `/* ... /* ... */ ... */`
        if b == 47 and i + 1 < n and data[i + 1] == 42:
            block_start_line = cur_line
            classes[i] = BYTE_COMMENT
            classes[i + 1] = BYTE_COMMENT
            i += 2
            depth = 1
            while i < n and depth > 0:
                ci = data[i]
                if ci == 10:
                    classes[i] = BYTE_WS
                    cur_line += 1
                    line_started_in_literal[cur_line] = False
                    i += 1
                elif ci == 47 and i + 1 < n and data[i + 1] == 42:
                    classes[i] = BYTE_COMMENT
                    classes[i + 1] = BYTE_COMMENT
                    depth += 1
                    i += 2
                elif ci == 42 and i + 1 < n and data[i + 1] == 47:
                    classes[i] = BYTE_COMMENT
                    classes[i + 1] = BYTE_COMMENT
                    depth -= 1
                    i += 2
                else:
                    classes[i] = BYTE_COMMENT
                    i += 1
            if depth > 0 and unclosed_block_start_line is None:
                unclosed_block_start_line = block_start_line
            continue

        prev_blocks_prefix = (
            i > 0
            and classes[i - 1] == BYTE_CODE
            and (_is_rust_ident_byte(data[i - 1]) or data[i - 1] == 39)
        )

        # Raw strings: r"...", r#"..."#, br#"..."#, cr#"..."#
        if not prev_blocks_prefix:
            raw_prefix_end: Optional[int] = None
            if b == 114:  # 'r'
                raw_prefix_end = i + 1
            elif b in (98, 99) and i + 1 < n and data[i + 1] == 114:  # 'br' or 'cr'
                raw_prefix_end = i + 2
            if raw_prefix_end is not None:
                j = raw_prefix_end
                h_count = 0
                while j < n and data[j] == 35:  # '#'
                    h_count += 1
                    j += 1
                if j < n and data[j] == 34:  # '"'
                    for k in range(i, j + 1):
                        classes[k] = BYTE_LITERAL
                    i = j + 1
                    closed = False
                    while i < n:
                        ci = data[i]
                        if ci == 10:
                            classes[i] = BYTE_LITERAL
                            cur_line += 1
                            line_started_in_literal[cur_line] = True
                            i += 1
                        elif ci == 34:  # '"'
                            if i + 1 + h_count <= n and all(
                                data[i + 1 + h] == 35 for h in range(h_count)
                            ):
                                for k in range(i, i + 1 + h_count):
                                    classes[k] = BYTE_LITERAL
                                i += 1 + h_count
                                closed = True
                                break
                            classes[i] = BYTE_LITERAL
                            i += 1
                        else:
                            classes[i] = BYTE_LITERAL
                            i += 1
                    if closed:
                        i = _consume_rust_literal_suffix_bytes(data, classes, i)
                    else:
                        has_unclosed_literal = True
                    continue

        # Raw identifier `r#<ident>` (e.g. `r#external`, `r#r"\"/*"`)
        if (
            not prev_blocks_prefix
            and b == 114
            and i + 2 < n
            and data[i + 1] == 35
            and _rust_ws_len_bytes(data, i + 2) == 0
            and _is_rust_ident_start_byte(data[i + 2])
        ):
            classes[i] = BYTE_CODE
            classes[i + 1] = BYTE_CODE
            i += 2
            while i < n and _rust_ws_len_bytes(data, i) == 0 and _is_rust_ident_byte(data[i]):
                classes[i] = BYTE_CODE
                i += 1
            continue

        # Normal / byte / C string literals: "...", b"...", c"..."
        str_prefix_len: Optional[int] = None
        if b == 34:  # '"'
            str_prefix_len = 0
        elif b in (98, 99) and i + 1 < n and data[i + 1] == 34 and not prev_blocks_prefix:
            str_prefix_len = 1
        if str_prefix_len is not None:
            for k in range(i, i + str_prefix_len + 1):
                classes[k] = BYTE_LITERAL
            i += str_prefix_len + 1
            closed = False
            while i < n:
                ci = data[i]
                if ci == 10:
                    classes[i] = BYTE_LITERAL
                    cur_line += 1
                    line_started_in_literal[cur_line] = True
                    i += 1
                elif ci == 92:  # '\\'
                    classes[i] = BYTE_LITERAL
                    i += 1
                    if i < n:
                        if data[i] == 10:
                            classes[i] = BYTE_LITERAL
                            cur_line += 1
                            line_started_in_literal[cur_line] = True
                            i += 1
                        else:
                            classes[i] = BYTE_LITERAL
                            i += 1
                elif ci == 34:  # '"'
                    classes[i] = BYTE_LITERAL
                    i += 1
                    closed = True
                    break
                else:
                    classes[i] = BYTE_LITERAL
                    i += 1
            if closed:
                i = _consume_rust_literal_suffix_bytes(data, classes, i)
            else:
                has_unclosed_literal = True
            continue

        # Byte char literal: b'...'
        if b == 98 and i + 1 < n and data[i + 1] == 39 and not prev_blocks_prefix:
            end_ch = _match_rust_char_literal(data, i + 1)
            if end_ch is not None:
                for k in range(i, end_ch):
                    classes[k] = BYTE_LITERAL
                i = _consume_rust_literal_suffix_bytes(data, classes, end_ch)
                continue

        # Char literal vs lifetime ('a, 'static, 'r, 'b, 'c, 'ér)
        if b == 39:
            end_ch = _match_rust_char_literal(data, i)
            if end_ch is not None:
                for k in range(i, end_ch):
                    classes[k] = BYTE_LITERAL
                i = _consume_rust_literal_suffix_bytes(data, classes, end_ch)
                continue
            # Consume lifetime identifier (`'r`, `'b`, `'c`, `'ér`, `'static`, etc.) as BYTE_CODE
            # so `'r"..."` and `'ér"..."` are lexed as lifetime followed by normal string `"..."`.
            classes[i] = BYTE_CODE
            i += 1
            if i < n and _rust_ws_len_bytes(data, i) == 0 and _is_rust_ident_start_byte(data[i]):
                while i < n and _rust_ws_len_bytes(data, i) == 0 and _is_rust_ident_byte(data[i]):
                    classes[i] = BYTE_CODE
                    i += 1
            continue

        classes[i] = BYTE_CODE
        i += 1

    return data, classes, line_started_in_literal, unclosed_block_start_line, has_shebang, has_unclosed_literal


def lex_rust_byte_classes(source: Union[str, bytes]) -> Tuple[bytes, bytearray, Dict[int, bool], Optional[int]]:
    """Whole-file stateful Rust byte-class lexer (`WS`, `COMMENT`, `LITERAL`, `CODE`).

    Handles:
      - Optional UTF-8 BOM + Rust initial shebang (`#!` unless `#![`),
      - `//` line comments (incl. `///`, `//!`),
      - nested `/* /* ... */ */` block comments,
      - `"..."`, `b"..."`, `c"..."` strings with backslash escapes and multiline spans,
      - `r#"..."#`, `br#"..."#`, `cr#"..."#` raw strings with arbitrary `#` counts,
      - char/byte literals (`'a'`, `'\\''`, `b'x'`, unlimited `'\\u{...}'`) vs lifetimes (`'a`, `'r`, `'static`).

    Returns `(data_bytes, classes_bytearray, line_started_in_literal, unclosed_block_start_line)`.
    """
    data, classes, line_started_in_literal, unclosed_block_start_line, _, _ = _lex_rust_byte_classes_ext(source)
    return data, classes, line_started_in_literal, unclosed_block_start_line


def _non_exec_lines_from_classes(
    data: bytes,
    classes: bytearray,
    line_started_in_literal: Mapping[int, bool],
    unclosed_block_start_line: Optional[int],
) -> Set[int]:
    n = len(data)
    skippable: Set[int] = set()
    if n == 0:
        return skippable

    lineno = 1
    line_start = 0
    while line_start <= n:
        lf = data.find(10, line_start)
        line_end = n if lf == -1 else lf
        if line_start == n and lf == -1:
            break

        if (
            not line_started_in_literal.get(lineno, False)
            and (unclosed_block_start_line is None or lineno < unclosed_block_start_line)
        ):
            has_literal = False
            code_runs: List[bytes] = []
            p = line_start
            while p < line_end:
                cls = classes[p]
                if cls == BYTE_LITERAL:
                    has_literal = True
                    break
                if cls == BYTE_CODE:
                    q = p
                    while q < line_end and classes[q] == BYTE_CODE:
                        q += 1
                    code_runs.append(data[p:q])
                    p = q
                else:
                    p += 1
            if not has_literal:
                if len(code_runs) == 0:
                    skippable.add(lineno)
                elif len(code_runs) == 1 and code_runs[0] in _RUST_LONE_BRACE_TOKENS:
                    skippable.add(lineno)

        if lf == -1:
            break
        line_start = lf + 1
        lineno += 1

    return skippable


def rust_non_exec_lines(source: Union[str, bytes]) -> Set[int]:
    """Return 1-indexed line numbers in Rust source eligible for non-exec suppression.

    Fails closed (returns empty set) if the file starts with a shebang or ends inside
    an unclosed block comment or string literal.

    A line is eligible ONLY if:
      - It does NOT start inside a string literal and contains ZERO `LITERAL` bytes,
      - It is NOT inside an unclosed block comment, AND
      - Either EVERY byte on the line is `WS`/`COMMENT`, OR the ONLY `CODE` token on the line
        is strictly a lone `{`, `}`, or `};`.

    NEVER suppresses `*x = launch();`, `/* c */ launch();`, `} else {`, `return;`,
    `#[attr]`, macro calls, or multiline string literal content.
    """
    (
        data,
        classes,
        line_started_in_literal,
        unclosed_block_start_line,
        has_shebang,
        has_unclosed_literal,
    ) = _lex_rust_byte_classes_ext(source)
    if has_shebang or unclosed_block_start_line is not None or has_unclosed_literal:
        return set()
    return _non_exec_lines_from_classes(data, classes, line_started_in_literal, unclosed_block_start_line)


_CPP_TRIGRAPHS = (b"??/", b"??=", b"??(", b"??)", b"??!", b"??<", b"??>", b"??-", b"??'")


def c_non_exec_lines(source: Union[str, bytes]) -> Set[int]:
    """Return 1-indexed line numbers in C/C++/CUDA source eligible for non-exec suppression.

    Handles C/C++ translation phase-2 backslash-newline splicing (`\\\\\\r?\\n`) with exact
    physical line tracking, C++14 digit separators (`1'0`, `0x1'f`, `0b1'0`), NON-NESTING
    `/* ... */` block comments, `//` line comments, `"..."`/`'...'` literals, and C++11 raw
    strings `R"delim(...)delim"`. Fails closed (empty set) on bare CR (`\\r` not followed by
    `\\n`), C++14 trigraphs, `__has_include`, or unclosed block comments or literals.
    """
    raw = source.encode("utf-8") if isinstance(source, str) else bytes(source)
    raw_n = len(raw)
    if raw_n == 0:
        return set()

    # Fail closed on bare carriage return (`\r` not immediately followed by `\n`), which Clang
    # treats as a line ending while Git physical line numbering counts only LF (`\n`).
    cr_pos = raw.find(13)
    while cr_pos != -1:
        if cr_pos + 1 >= raw_n or raw[cr_pos + 1] != 10:
            return set()
        cr_pos = raw.find(13, cr_pos + 1)

    # Fail closed on C++14 trigraphs or `__has_include` (header-name `<a/*b>` lexing ambiguity).
    if b"__has_include" in raw or any(tg in raw for tg in _CPP_TRIGRAPHS):
        return set()

    # Phase 2 physical line splicing (`\` followed by optional horizontal whitespace
    # `[ \t\v\f]*` and `\r?\n`) preserving exact 1-based physical line map.
    p = 3 if raw.startswith(b"\xef\xbb\xbf") else 0
    log_buf = bytearray()
    log_phys_line: List[int] = []
    phys_spliced_lines: Set[int] = set()
    phys_line = 1
    while p < raw_n:
        rb = raw[p]
        if rb == 92:  # '\\'
            q = p + 1
            while q < raw_n and raw[q] in (32, 9, 11, 12):  # ' ', '\t', '\v', '\f'
                q += 1
            if q < raw_n and raw[q] == 10:
                phys_spliced_lines.add(phys_line)
                phys_line += 1
                p = q + 1
                continue
            if q + 1 < raw_n and raw[q] == 13 and raw[q + 1] == 10:
                phys_spliced_lines.add(phys_line)
                phys_line += 1
                p = q + 2
                continue
        if rb == 10:
            log_buf.append(10)
            log_phys_line.append(phys_line)
            phys_line += 1
            p += 1
            continue
        log_buf.append(rb)
        log_phys_line.append(phys_line)
        p += 1

    total_phys_lines = phys_line - 1 if raw.endswith(b"\n") else phys_line
    data = bytes(log_buf)
    # Fail closed if a C/C++ file combines raw string literals (`R"..."`) with
    # backslash-newline splicing (C++ reverts phase-2 splices inside raw strings),
    # or forms a trigraph / `__has_include` across a line splice.
    if phys_spliced_lines and (b'R"' in raw or b'R"' in data):
        return set()
    if b"__has_include" in data or any(tg in data for tg in _CPP_TRIGRAPHS):
        return set()
    n = len(data)
    classes = bytearray(n)
    unclosed_block_start_line: Optional[int] = None
    has_unclosed_literal = False

    i = 0
    while i < n:
        b = data[i]
        if b in (10, 32, 9, 13, 11, 12):
            classes[i] = BYTE_WS
            i += 1
            continue

        # Line comment `//...`
        if b == 47 and i + 1 < n and data[i + 1] == 47:
            classes[i] = BYTE_COMMENT
            classes[i + 1] = BYTE_COMMENT
            i += 2
            while i < n and data[i] != 10:
                classes[i] = BYTE_COMMENT
                i += 1
            continue

        # NON-NESTING C/C++/CUDA block comment `/* ... */`
        if b == 47 and i + 1 < n and data[i + 1] == 42:
            block_start_line = log_phys_line[i]
            classes[i] = BYTE_COMMENT
            classes[i + 1] = BYTE_COMMENT
            i += 2
            closed = False
            while i < n:
                ci = data[i]
                if ci == 10:
                    classes[i] = BYTE_WS
                    i += 1
                elif ci == 42 and i + 1 < n and data[i + 1] == 47:
                    classes[i] = BYTE_COMMENT
                    classes[i + 1] = BYTE_COMMENT
                    i += 2
                    closed = True
                    break
                else:
                    classes[i] = BYTE_COMMENT
                    i += 1
            if not closed and unclosed_block_start_line is None:
                unclosed_block_start_line = block_start_line
            continue

        # C++11 raw string literal: R"delim(...)delim" (optionally prefixed with u8/u/U/L)
        if b == 82 and i + 1 < n and data[i + 1] == 34:  # R"
            prev_ok = (
                i == 0
                or not _is_rust_ident_byte(data[i - 1])
                or (i >= 1 and data[i - 1] in (117, 85, 76) and (i == 1 or not _is_rust_ident_byte(data[i - 2])))
                or (i >= 2 and data[i - 2:i] == b"u8" and (i == 2 or not _is_rust_ident_byte(data[i - 3])))
            )
            if prev_ok:
                j = i + 2
                while j < n and j - (i + 2) <= 16 and data[j] not in (40, 41, 92, 32, 9, 10, 11, 12, 13):
                    j += 1
                if j < n and data[j] == 40:  # '('
                    delim = b")" + data[i + 2:j] + b'"'
                    for k in range(i, j + 1):
                        classes[k] = BYTE_LITERAL
                    i = j + 1
                    end_pos = data.find(delim, i)
                    if end_pos == -1:
                        while i < n:
                            classes[i] = BYTE_LITERAL
                            i += 1
                        has_unclosed_literal = True
                    else:
                        end_after = end_pos + len(delim)
                        while i < end_after:
                            classes[i] = BYTE_LITERAL
                            i += 1
                    continue

        # C/C++ preprocessing numeric literal (`pp-number`) with C++14 digit separators (`1'0`, `0x1'f`, `0b1'0`)
        is_pp_num_start = (
            (48 <= b <= 57) or (b == 46 and i + 1 < n and 48 <= data[i + 1] <= 57)
        ) and not (i > 0 and _is_rust_ident_byte(data[i - 1]))
        if is_pp_num_start:
            classes[i] = BYTE_CODE
            i += 1
            while i < n:
                ci = data[i]
                if ci == 39 and i + 1 < n and (
                    (48 <= data[i + 1] <= 57)
                    or (65 <= data[i + 1] <= 90)
                    or (97 <= data[i + 1] <= 122)
                    or data[i + 1] == 95
                ):
                    classes[i] = BYTE_CODE
                    classes[i + 1] = BYTE_CODE
                    i += 2
                elif ci in (69, 101, 80, 112) and i + 1 < n and data[i + 1] in (43, 45):
                    classes[i] = BYTE_CODE
                    classes[i + 1] = BYTE_CODE
                    i += 2
                elif (
                    (48 <= ci <= 57)
                    or (65 <= ci <= 90)
                    or (97 <= ci <= 122)
                    or ci in (95, 46)
                ):
                    classes[i] = BYTE_CODE
                    i += 1
                else:
                    break
            continue

        # Standard C/C++ string `"..."` or char `'...'` literal (never spans a raw newline!)
        if b in (34, 39):
            quote = b
            classes[i] = BYTE_LITERAL
            i += 1
            closed = False
            while i < n:
                ci = data[i]
                if ci == 10:  # unclosed literal before newline -> fail closed
                    break
                if ci == 92:  # '\\'
                    classes[i] = BYTE_LITERAL
                    i += 1
                    if i < n:
                        if data[i] == 10:
                            break
                        classes[i] = BYTE_LITERAL
                        i += 1
                elif ci == quote:
                    classes[i] = BYTE_LITERAL
                    i += 1
                    closed = True
                    break
                else:
                    classes[i] = BYTE_LITERAL
                    i += 1
            if not closed:
                has_unclosed_literal = True
            continue

        classes[i] = BYTE_CODE
        i += 1

    if unclosed_block_start_line is not None or has_unclosed_literal:
        return set()

    # Map logical token byte classes back to 1-based physical lines
    phys_has_literal: Set[int] = set()
    phys_has_any_byte: Set[int] = set()
    phys_code_runs: Dict[int, List[bytearray]] = {}
    for k in range(n):
        pl = log_phys_line[k]
        phys_has_any_byte.add(pl)
        cls = classes[k]
        if cls == BYTE_LITERAL:
            phys_has_literal.add(pl)
        elif cls == BYTE_CODE:
            runs = phys_code_runs.setdefault(pl, [])
            if k > 0 and log_phys_line[k - 1] == pl and classes[k - 1] == BYTE_CODE and runs:
                runs[-1].append(data[k])
            else:
                runs.append(bytearray([data[k]]))

    skippable: Set[int] = set()
    for pl in range(1, total_phys_lines + 1):
        if pl in phys_has_literal:
            continue
        # Never skip a line consisting solely of a bare `\` continuation splice
        if pl in phys_spliced_lines and pl not in phys_has_any_byte:
            continue
        runs = phys_code_runs.get(pl)
        if not runs:
            skippable.add(pl)
        elif len(runs) == 1 and bytes(runs[0]) in _RUST_LONE_BRACE_TOKENS:
            skippable.add(pl)
    return skippable


def _python_non_exec_lines(source: str) -> Set[int]:
    """Return 1-indexed line numbers in Python source that are purely blank/comment/standalone-docstring/delimiters.

    Uses both `ast` and `tokenize` so a docstring sharing a line with executable code
    (e.g. `\"\"\"doc\"\"\"; launch()`) is NEVER misclassified as non-executable. Fails closed
    (returns empty set) on syntax or tokenization errors.
    """
    lines = _split_lf_lines(source)
    if not lines:
        return set()

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()

    # Exact (lineno, col_offset) positions of true module/class/function docstring Expr nodes
    doc_starts: Set[Tuple[int, int]] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", None)
            if body and isinstance(body[0], ast.Expr):
                val = body[0].value
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    doc_starts.add((body[0].lineno, body[0].col_offset))

    trivia_types = {
        tokenize.ENCODING,
        tokenize.ENDMARKER,
        tokenize.NL,
        tokenize.NEWLINE,
        tokenize.INDENT,
        tokenize.DEDENT,
        tokenize.COMMENT,
    }

    doc_token_lines: Set[int] = set()
    non_doc_tokens: Dict[int, List[Tuple[int, str]]] = {}

    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type in trivia_types:
                continue
            s_ln, s_col = tok.start
            e_ln, _ = tok.end
            if tok.type == tokenize.STRING and (s_ln, s_col) in doc_starts:
                doc_token_lines.update(range(s_ln, e_ln + 1))
                continue
            for ln in range(s_ln, e_ln + 1):
                non_doc_tokens.setdefault(ln, []).append((tok.type, tok.string))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return set()

    skippable: Set[int] = set()
    for lineno in range(1, len(lines) + 1):
        toks = non_doc_tokens.get(lineno)
        if not toks:
            # Pure blank, pure comment, or pure standalone docstring line (with zero other tokens)
            skippable.add(lineno)
            continue
        if lineno in doc_token_lines:
            # Docstring shares this line with executable token(s) -> NEVER skip!
            continue
        if any(tt == tokenize.STRING for tt, _ in toks):
            # Non-docstring string literal content -> NEVER skip!
            continue
        joined = "".join(ts for _, ts in toks)
        if joined in _NON_EXEC_PY_DELIMS:
            skippable.add(lineno)
    return skippable


_GIT_C_ESCAPES = {
    '"': 0x22,
    "\\": 0x5C,
    "a": 0x07,
    "b": 0x08,
    "f": 0x0C,
    "n": 0x0A,
    "r": 0x0D,
    "t": 0x09,
    "v": 0x0B,
}


def _unquote_git_path(raw: str) -> str:
    """Decode Git C-style quoted diff paths without double-encoding non-ASCII UTF-8 characters."""
    raw = raw.strip()
    if raw.startswith('"') and raw.endswith('"') and len(raw) >= 2:
        inner = raw[1:-1]
        buf = bytearray()
        i = 0
        n = len(inner)
        while i < n:
            ch = inner[i]
            if ch == "\\" and i + 1 < n:
                nxt = inner[i + 1]
                if nxt in _GIT_C_ESCAPES:
                    buf.append(_GIT_C_ESCAPES[nxt])
                    i += 2
                    continue
                if nxt in "01234567":
                    j = i + 1
                    while j < n and j < i + 4 and inner[j] in "01234567":
                        j += 1
                    buf.append(int(inner[i + 1 : j], 8) & 0xFF)
                    i = j
                    continue
                buf.extend(nxt.encode("utf-8"))
                i += 2
                continue
            buf.extend(ch.encode("utf-8"))
            i += 1
        raw = buf.decode("utf-8", errors="replace")
    if raw.startswith("a/") or raw.startswith("b/"):
        raw = raw[2:]
    return raw


def _parse_diff_git_header_path(line: str) -> Optional[str]:
    """Extract the target (b/) path from a `diff --git a/... b/...` header line."""
    rest = line[len("diff --git "):].strip()
    if not rest:
        return None
    # Handle quoted paths: `"a/foo bar" "b/foo bar"`
    if rest.endswith('"'):
        idx = rest.rfind(' "')
        if idx != -1:
            return _unquote_git_path(rest[idx + 1 :])
    # Standard unquoted `a/<path> b/<path>`
    marker = " b/"
    pos = rest.rfind(marker)
    if pos != -1:
        return rest[pos + len(marker) :].strip()
    parts = rest.split()
    if len(parts) >= 2:
        return _unquote_git_path(parts[-1])
    return None


def _parse_unified_diff(stdout_txt: str) -> Tuple[Dict[str, Dict[int, str]], List[str]]:
    """Parse unified git diff output tracking hunk line counts and rejecting binary source diffs.

    Returns `(raw_changes, binary_source_files)`:
      - `raw_changes`: `{rel_path: {new_line: line_text}}` for `EXECUTABLE_EXTS`.
      - `binary_source_files`: sorted list of non-doc source files (`_BINARY_REJECT_SOURCE_EXTS`)
        that git reported as `Binary files ... differ` or `GIT binary patch`.
    """
    raw_changes: Dict[str, Dict[int, str]] = {}
    binary_sources: Set[str] = set()
    cur_diff_file: Optional[str] = None
    cur_file: Optional[str] = None
    cur_line = 0
    old_rem = 0
    new_rem = 0
    in_hunk = False

    for line in _split_lf_lines(stdout_txt):
        if in_hunk:
            if line.startswith("+") and new_rem > 0:
                if cur_file is not None:
                    raw_changes[cur_file][cur_line] = line[1:]
                cur_line += 1
                new_rem -= 1
                if old_rem == 0 and new_rem == 0:
                    in_hunk = False
                continue
            if line.startswith("-") and old_rem > 0:
                old_rem -= 1
                if old_rem == 0 and new_rem == 0:
                    in_hunk = False
                continue
            if line.startswith(" ") and (old_rem > 0 or new_rem > 0):
                if old_rem > 0:
                    old_rem -= 1
                if new_rem > 0:
                    cur_line += 1
                    new_rem -= 1
                if old_rem == 0 and new_rem == 0:
                    in_hunk = False
                continue
            if line.startswith("\\"):
                continue
            in_hunk = False

        if line.startswith("diff --git "):
            cur_diff_file = _parse_diff_git_header_path(line)
            cur_file = None
            in_hunk = False
            continue

        if line.startswith("Binary files "):
            bm = _BINARY_FILES_RE.match(line)
            cands: List[str] = []
            if bm:
                for side in (bm.group(1).strip(), bm.group(2).strip()):
                    if side and side != "/dev/null":
                        cands.append(_unquote_git_path(side))
            if cur_diff_file:
                cands.append(cur_diff_file)
            for cand in cands:
                if Path(cand).suffix.lower() in _BINARY_REJECT_SOURCE_EXTS:
                    binary_sources.add(cand)
            cur_file = None
            in_hunk = False
            continue

        if line == "GIT binary patch":
            if cur_diff_file and Path(cur_diff_file).suffix.lower() in _BINARY_REJECT_SOURCE_EXTS:
                binary_sources.add(cur_diff_file)
            cur_file = None
            in_hunk = False
            continue

        if line.startswith("+++ "):
            target = line[4:].strip()
            if target == "/dev/null":
                cur_file = None
            else:
                rel = _unquote_git_path(target)
                cur_diff_file = rel
                if Path(rel).suffix.lower() in EXECUTABLE_EXTS:
                    cur_file = rel
                    raw_changes.setdefault(cur_file, {})
                else:
                    cur_file = None
            in_hunk = False
            continue

        if line.startswith("@@ "):
            m = _HUNK_RE.match(line)
            if not m:
                in_hunk = False
                continue
            old_rem = int(m.group(1)) if m.group(1) is not None else 1
            new_start = int(m.group(2))
            new_rem = int(m.group(3)) if m.group(3) is not None else 1
            cur_line = new_start
            in_hunk = (old_rem > 0) or (new_rem > 0)
            continue

    return (
        {rel: dict(sorted(lm.items())) for rel, lm in sorted(raw_changes.items()) if lm},
        sorted(binary_sources),
    )


def _extract_raw_changed_lines_with_binary(
    repo_p: Path,
    base: str,
    head: str = "WORKTREE",
) -> Tuple[Dict[str, Dict[int, str]], List[str]]:
    """Run `git diff -U0 --text --no-textconv --no-ext-diff <base> [<head>]` and extract changed lines + binary source files."""
    cmd = [
        "git",
        "-C",
        str(repo_p),
        "-c",
        "core.quotepath=false",
        "diff",
        "-U0",
        "--no-color",
        "--text",
        "--no-textconv",
        "--no-ext-diff",
        base,
    ]
    if head != "WORKTREE":
        cmd.append(head)
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        err_txt = (proc.stderr or proc.stdout).decode("utf-8", errors="replace").strip()
        raise DiffCoverageError(f"git diff failed for {base}..{head}: {err_txt}")

    stdout_txt = proc.stdout.decode("utf-8", errors="replace")
    return _parse_unified_diff(stdout_txt)


def _extract_raw_changed_lines(
    repo_p: Path,
    base: str,
    head: str = "WORKTREE",
) -> Dict[str, Dict[int, str]]:
    """Run `git diff -U0 --text --no-textconv --no-ext-diff <base> [<head>]` and extract ALL raw added/modified lines."""
    raw_changes, binary_sources = _extract_raw_changed_lines_with_binary(repo_p, base, head)
    if binary_sources:
        raise DiffCoverageError(
            f"Refusing binary/unenumerable git diff for source file(s): {', '.join(binary_sources)}"
        )
    return raw_changes


def _non_exec_lines_for_ext(ext: str, head_src: Optional[str]) -> Set[int]:
    if head_src is None:
        return set()
    if ext == ".py":
        return _python_non_exec_lines(head_src)
    if ext in _C_LIKE_EXTS:
        return c_non_exec_lines(head_src)
    return rust_non_exec_lines(head_src)


def extract_changed_lines(
    repo: Path,
    base: str,
    head: str = "WORKTREE",
) -> Dict[str, Dict[int, str]]:
    """Run `git diff -U0 --text --no-textconv --no-ext-diff <base> [<head>]` and extract modified executable lines.

    Uses the whole-file stateful Rust lexer for `.rs`, non-nesting C/C++/CUDA lexer for
    `.c`/`.cc`/`.cpp`/`.cxx`/`.h`/`.hpp`/`.cu`/`.cuh`, and AST+tokenize analysis for `.py`.
    Fails closed on binary source diffs, shebangs, unclosed comments/literals, or syntax errors.
    """
    repo_p = Path(repo).resolve()
    raw_changes = _extract_raw_changed_lines(repo_p, base, head)
    filtered: Dict[str, Dict[int, str]] = {}
    for rel, line_map in raw_changes.items():
        ext = Path(rel).suffix.lower()
        head_src = _git_show_text(repo_p, head, rel)
        non_exec = _non_exec_lines_for_ext(ext, head_src)
        kept = {ln: txt for ln, txt in line_map.items() if ln not in non_exec}
        if kept:
            filtered[rel] = kept
    return filtered


def _git_rev_parse(repo: Path, rev: str) -> str:
    target = "HEAD" if rev == "WORKTREE" else rev
    proc = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", target],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else rev


def _format_branch_label(fmt: str, b_line: int, b_id: Any, occ: int, total_for_key: int) -> str:
    if fmt == "coverage.py":
        return f"{b_line}->{b_id}"
    if fmt == "lcov":
        return f"block:branch={b_id}"
    if fmt == "llvm-cov":
        if total_for_key == 2:
            side = "true" if occ == 0 else "false"
            return f"col={b_id}:{side}"
        if total_for_key > 2:
            return f"col={b_id}#{occ}"
        return f"col={b_id}"
    return f"{b_id}" if total_for_key == 1 else f"{b_id}#{occ}"


def evaluate_diff_coverage(
    repo: Path,
    base: str,
    head: str,
    coverage_paths: Sequence[Union[Path, str]],
    *,
    framework: str = "all",
) -> Dict[str, Any]:
    """Intersect git-changed executable lines/branches with normalized parity coverage artifacts.

    Suppression of non-executable lines is applied ONLY to unmapped lines in matched files
    via the whole-file stateful lexer; explicit zero-hit records (`DA:N,0`), branch obligations
    on raw changed lines, and unmatched files are NEVER suppressed.
    """
    repo_p = Path(repo).resolve()
    raw_changed, binary_sources = _extract_raw_changed_lines_with_binary(repo_p, base, head)

    merged_cov: Dict[str, Dict[str, Any]] = {}
    for cp in coverage_paths:
        art = load_coverage_artifact(Path(cp), repo=repo_p)
        for rel, fcov in art.items():
            if rel not in merged_cov:
                merged_cov[rel] = {
                    "lines": dict(fcov.get("lines") or {}),
                    "branches": list(fcov.get("branches") or []),
                    "format": fcov.get("format", "unknown"),
                }
            else:
                dst_l = merged_cov[rel]["lines"]
                for ln, hits in (fcov.get("lines") or {}).items():
                    dst_l[ln] = dst_l.get(ln, 0) + hits
                merged_cov[rel]["branches"] = _merge_branch_lists(
                    merged_cov[rel]["branches"],
                    fcov.get("branches") or [],
                )

    missing_files: List[str] = []
    uncovered_lines: List[Dict[str, Any]] = []
    uncovered_branches: List[Dict[str, Any]] = []
    total_changed_lines = 0
    covered_lines = 0
    unmapped_lines = 0
    skipped_non_exec_lines = 0
    total_changed_branches = 0
    covered_branches = 0

    for rel, raw_line_map in sorted(raw_changed.items()):
        if rel not in merged_cov:
            # Unmatched file: fail closed without suppressing any changed lines
            missing_files.append(rel)
            total_changed_lines += len(raw_line_map)
            unmapped_lines += len(raw_line_map)
            for ln, src in sorted(raw_line_map.items()):
                uncovered_lines.append({
                    "file": rel,
                    "line": ln,
                    "hits": 0,
                    "source": src.strip(),
                    "reason": "file_missing_from_coverage",
                })
            continue

        fcov = merged_cov[rel]
        line_hits: Mapping[int, int] = fcov.get("lines") or {}
        file_branches: Sequence[Tuple[int, Any, int]] = fcov.get("branches") or []
        fmt = str(fcov.get("format", "unknown"))

        # Compute whole-file lexical non-executable lines ONLY for unmapped lines in this matched file
        ext = Path(rel).suffix.lower()
        head_src = _git_show_text(repo_p, head, rel)
        non_exec = _non_exec_lines_for_ext(ext, head_src)

        for ln, src in sorted(raw_line_map.items()):
            hits = line_hits.get(ln)
            if hits is None:
                if ln in non_exec:
                    skipped_non_exec_lines += 1
                    continue
                total_changed_lines += 1
                unmapped_lines += 1
                uncovered_lines.append({
                    "file": rel,
                    "line": ln,
                    "hits": 0,
                    "source": src.strip(),
                    "reason": "line_missing_from_coverage",
                })
            elif hits == 0:
                # Explicit zero-hit record: NEVER suppress!
                total_changed_lines += 1
                uncovered_lines.append({
                    "file": rel,
                    "line": ln,
                    "hits": 0,
                    "source": src.strip(),
                })
            else:
                total_changed_lines += 1
                covered_lines += 1

        # Branch checks ALWAYS run against raw changed lines (NEVER filtered!)
        key_totals: Dict[Tuple[int, Any], int] = {}
        for b_ln, b_id, _b_hits in file_branches:
            key_totals[(b_ln, b_id)] = key_totals.get((b_ln, b_id), 0) + 1

        seen_occ: Dict[Tuple[int, Any], int] = {}
        for b_ln, b_id, b_hits in file_branches:
            occ = seen_occ.get((b_ln, b_id), 0)
            seen_occ[(b_ln, b_id)] = occ + 1
            if b_ln not in raw_line_map:
                continue
            total_changed_branches += 1
            if b_hits == 0:
                label = _format_branch_label(fmt, b_ln, b_id, occ, key_totals[(b_ln, b_id)])
                uncovered_branches.append({
                    "file": rel,
                    "line": b_ln,
                    "branch": label,
                    "hits": 0,
                    "source": raw_line_map[b_ln].strip(),
                })
            else:
                covered_branches += 1

    for b_rel in binary_sources:
        if b_rel not in missing_files:
            missing_files.append(b_rel)
        total_changed_lines += 1
        unmapped_lines += 1
        uncovered_lines.append({
            "file": b_rel,
            "line": 0,
            "hits": 0,
            "source": "",
            "reason": "binary_source_diff_unenumerable",
        })

    has_unexercised_diff = bool(
        uncovered_lines or uncovered_branches or missing_files or binary_sources or unmapped_lines > 0
    )
    verdict = "UNCOVERED" if has_unexercised_diff else "PASS"
    base_sha = _git_rev_parse(repo_p, base)
    head_sha = _git_rev_parse(repo_p, head)
    st_proc = subprocess.run(
        ["git", "-C", str(repo_p), "status", "--porcelain=v1", "--untracked-files=normal"],
        capture_output=True,
        text=True,
        check=False,
    )
    worktree_dirty = (st_proc.returncode != 0) or bool(st_proc.stdout.strip())

    core: Dict[str, Any] = {
        "schema": DIFF_COVERAGE_SCHEMA,
        "kind": "diff_coverage",
        "framework": framework,
        "base_revision": base_sha,
        "git_revision": head_sha,
        "worktree_dirty": worktree_dirty,
        "verdict": verdict,
        "has_unexercised_diff": has_unexercised_diff,
        "coverage_artifacts": [str(Path(p)) for p in coverage_paths],
        "changed_files": sorted(set(raw_changed.keys()) | set(binary_sources)),
        "changed_executable_lines": total_changed_lines,
        "covered_lines": covered_lines,
        "unmapped_lines": unmapped_lines,
        "skipped_non_exec_lines": skipped_non_exec_lines,
        "changed_branches": total_changed_branches,
        "covered_branches": covered_branches,
        "missing_files": sorted(missing_files),
        "binary_source_files": sorted(binary_sources),
        "uncovered_lines": uncovered_lines,
        "uncovered_branches": uncovered_branches,
    }
    digest = hashlib.sha256(_canonical_json(core)).hexdigest()
    return {**core, "receipt_sha256": digest}


def _collect_ast_executable_lines_and_branches(
    source: str,
    executed_lines: Set[int],
) -> Tuple[Set[int], Set[int], List[List[int]], List[List[int]]]:
    """Use stdlib `ast` to find executable statement lines and `if`-branch targets in a Python file."""
    tree = ast.parse(source)
    doc_nodes: Set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", None)
            if body and isinstance(body[0], ast.Expr):
                val = body[0].value
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    doc_nodes.add(id(body[0]))

    all_exec: Set[int] = set()
    effective_exec: Set[int] = set(executed_lines)

    # Top-level module imports already ran before `fn()` if any line in the module executed
    module_was_active = bool(executed_lines)
    top_level_imports: Set[int] = set()
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            top_level_imports.add(stmt.lineno)

    _SIMPLE_STMTS = (
        ast.Assign,
        ast.AugAssign,
        ast.AnnAssign,
        ast.Return,
        ast.Raise,
        ast.Assert,
        ast.Delete,
        ast.Pass,
        ast.Break,
        ast.Continue,
        ast.Import,
        ast.ImportFrom,
        ast.Global,
        ast.Nonlocal,
    )
    _COMPOUND_HEADS = (
        ast.If,
        ast.For,
        ast.AsyncFor,
        ast.While,
        ast.With,
        ast.AsyncWith,
    )

    for node in ast.walk(tree):
        if isinstance(node, ast.Expr):
            if id(node) not in doc_nodes:
                all_exec.add(node.lineno)
        elif isinstance(node, _SIMPLE_STMTS) or isinstance(node, _COMPOUND_HEADS):
            all_exec.add(node.lineno)
        elif isinstance(node, ast.ExceptHandler):
            all_exec.add(node.lineno)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            all_exec.add(node.lineno)
            end_ln = getattr(node, "end_lineno", node.lineno) or node.lineno
            # If the module was imported before tracing started, a called function's `def` line
            # ran at import time; mark `def` as executed iff at least one line in its body ran.
            if any(node.lineno < ln <= end_ln for ln in executed_lines):
                effective_exec.add(node.lineno)

    if module_was_active:
        effective_exec.update(top_level_imports)

    # Also ensure every actually traced line is known
    all_exec.update(effective_exec)

    # Compute branch edges for `ast.If` statements
    exec_branches: List[List[int]] = []
    miss_branches: List[List[int]] = []

    def _first_exec_line(stmts: Sequence[ast.stmt]) -> Optional[int]:
        for s in stmts:
            if isinstance(s, ast.Expr) and id(s) in doc_nodes:
                continue
            return s.lineno
        return None

    def _walk_block(stmts: Sequence[ast.stmt], exit_target: int) -> None:
        for i, stmt in enumerate(stmts):
            next_ln = _first_exec_line(stmts[i + 1 :]) if i + 1 < len(stmts) else None
            fallthrough = next_ln if next_ln is not None else exit_target

            if isinstance(stmt, ast.If):
                if stmt.lineno in effective_exec:
                    true_ln = _first_exec_line(stmt.body)
                    if true_ln is not None:
                        if true_ln in effective_exec:
                            exec_branches.append([stmt.lineno, true_ln])
                        else:
                            miss_branches.append([stmt.lineno, true_ln])

                    if stmt.orelse:
                        false_ln = _first_exec_line(stmt.orelse)
                        if false_ln is not None:
                            if false_ln in effective_exec:
                                exec_branches.append([stmt.lineno, false_ln])
                            else:
                                miss_branches.append([stmt.lineno, false_ln])
                    else:
                        if fallthrough > 0:
                            if fallthrough in effective_exec:
                                exec_branches.append([stmt.lineno, fallthrough])
                            else:
                                miss_branches.append([stmt.lineno, fallthrough])
                _walk_block(stmt.body, fallthrough)
                if stmt.orelse:
                    _walk_block(stmt.orelse, fallthrough)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _walk_block(stmt.body, -stmt.lineno)
            elif isinstance(stmt, ast.ClassDef):
                _walk_block(stmt.body, -stmt.lineno)
            elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
                _walk_block(stmt.body, stmt.lineno)
                if stmt.orelse:
                    _walk_block(stmt.orelse, fallthrough)
            elif isinstance(stmt, (ast.With, ast.AsyncWith)):
                _walk_block(stmt.body, fallthrough)
            elif isinstance(stmt, ast.Try):
                _walk_block(stmt.body, fallthrough)
                for h in stmt.handlers:
                    _walk_block(h.body, fallthrough)
                if stmt.orelse:
                    _walk_block(stmt.orelse, fallthrough)
                if stmt.finalbody:
                    _walk_block(stmt.finalbody, fallthrough)

    _walk_block(tree.body, -1)
    return effective_exec, all_exec, exec_branches, miss_branches


def trace_python_callable_to_coverage_json(
    fn: Callable[[], Any],
    *,
    repo: Path,
    out_json: Path,
) -> Dict[str, Any]:
    """Trace a Python callable with stdlib `sys.settrace` and emit a `coverage.py`-compatible JSON artifact.

    Uses `ast` to discover executable statements and `if`-branches inside every traced repo `.py` file,
    so unexecuted lines and branches inside called functions appear in `missing_lines` / `missing_branches`.
    """
    repo_res = Path(repo).resolve()
    executed_by_file: Dict[str, Set[int]] = {}
    path_cache: Dict[str, Optional[str]] = {}

    def _rel_if_in_repo(filename: str) -> Optional[str]:
        if filename in path_cache:
            return path_cache[filename]
        if not filename or filename.startswith("<") or not filename.endswith(".py"):
            path_cache[filename] = None
            return None
        try:
            rel = Path(filename).resolve().relative_to(repo_res).as_posix()
        except ValueError:
            rel = None
        path_cache[filename] = rel
        return rel

    def _tracer(frame: Any, event: str, _arg: Any) -> Any:
        if event == "call":
            rel = _rel_if_in_repo(frame.f_code.co_filename)
            if rel is None:
                return None
            return _tracer
        if event == "line":
            rel = _rel_if_in_repo(frame.f_code.co_filename)
            if rel is not None:
                executed_by_file.setdefault(rel, set()).add(int(frame.f_lineno))
            return _tracer
        return _tracer

    prev_trace = sys.gettrace()
    sys.settrace(_tracer)
    try:
        fn()
    finally:
        sys.settrace(prev_trace)

    files_payload: Dict[str, Dict[str, Any]] = {}
    for rel, exec_set in sorted(executed_by_file.items()):
        fpath = repo_res / rel
        if not fpath.is_file():
            files_payload[rel] = {
                "executed_lines": sorted(exec_set),
                "missing_lines": [],
                "executed_branches": [],
                "missing_branches": [],
            }
            continue
        source = fpath.read_text(encoding="utf-8", errors="replace")
        eff_exec, all_exec, exec_br, miss_br = _collect_ast_executable_lines_and_branches(source, exec_set)
        missing = sorted(all_exec - eff_exec)
        files_payload[rel] = {
            "executed_lines": sorted(eff_exec),
            "missing_lines": missing,
            "executed_branches": sorted(exec_br),
            "missing_branches": sorted(miss_br),
        }

    payload: Dict[str, Any] = {
        "meta": {
            "format": 3,
            "version": "verikon.stdlib_trace.v1",
            "branch_coverage": True,
        },
        "files": files_payload,
    }
    out_p = Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload
