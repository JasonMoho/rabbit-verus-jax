"""Lean 4 formal verification scanner and build runner for `hepqual`.

Fail-closed guarantees:
  - Strips Lean 4 line comments (`-- ...`), nested block comments (`/- ... -/`, `/-! ... -/`, `/-- ... -/`),
    and string literals (`"..."`) while preserving exact 1-based line numbers.
  - Detects ANY forbidden proof escape in non-comment Lean code:
      * `sorry` (`\\bsorry\\b`)
      * `admit` (`\\badmit\\b`)
      * custom `axiom` declarations (`^\\s*(?:(?:private|protected|local|scoped)\\s+)*axiom\\b`)
  - Optionally runs `lean_cmd` (e.g. `lake build`) with `$HOME/.elan/bin` injected into `PATH`,
    failing closed on non-zero exit code OR any `sorryAx` / `declaration uses 'sorry'` output.
  - Never reports false PASS when `lean_dir` is missing, empty, or when `lake` is absent on the host
    (returns `MISSING_EVIDENCE` when `lake` is unavailable for a required `lean_cmd`).
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .config import FrameworkConfig
from .contracts import CheckResult

_THEOREM_RE = re.compile(
    r"^\s*(?:(?:private|protected|local|scoped)\s+)*(?:theorem|lemma)\b",
    re.MULTILINE,
)
_SORRY_RE = re.compile(r"\bsorry\b")
_ADMIT_RE = re.compile(r"\badmit\b")
_AXIOM_RE = re.compile(r"^\s*(?:(?:private|protected|local|scoped)\s+)*axiom\b")
_SORRY_AX_RE = re.compile(r"\bsorryAx\b|declaration uses 'sorry'")


def find_lake_binary() -> Optional[str]:
    """Locate the Lean 4 `lake` binary via PATH or `$HOME/.elan/bin/lake`."""
    hit = shutil.which("lake")
    if hit:
        return hit
    elan_lake = Path.home() / ".elan" / "bin" / "lake"
    if elan_lake.is_file():
        return str(elan_lake)
    return None


def _lean_subprocess_env() -> Dict[str, str]:
    """Return a copy of `os.environ` with `$HOME/.elan/bin` prepended to `PATH` when present."""
    env = os.environ.copy()
    elan_bin = Path.home() / ".elan" / "bin"
    if elan_bin.is_dir():
        elan_str = str(elan_bin)
        cur_path = env.get("PATH", "")
        parts = cur_path.split(os.pathsep) if cur_path else []
        if elan_str not in parts:
            env["PATH"] = f"{elan_str}{os.pathsep}{cur_path}" if cur_path else elan_str
    return env


def resolve_lean_dir(repo: Path, fw_dir: Optional[Path], lean_dir_str: str) -> Optional[Path]:
    """Resolve `cfg.lean_dir` against `repo` first, then `fw_dir`. Returns None if absent."""
    if not lean_dir_str:
        return None
    p = Path(lean_dir_str)
    if p.is_absolute():
        return p.resolve() if p.exists() else None
    cand_repo = repo / lean_dir_str
    if cand_repo.exists():
        return cand_repo.resolve()
    if fw_dir is not None:
        cand_fw = fw_dir / lean_dir_str
        if cand_fw.exists():
            return cand_fw.resolve()
    return None


def resolve_lean_cwd(repo: Path, lean_dir: Optional[Path]) -> Path:
    """Resolve the working directory for `lean_cmd` (`lakefile.toml`/`lakefile.lean` parent if present)."""
    if lean_dir is not None:
        if (lean_dir.parent / "lakefile.toml").is_file() or (lean_dir.parent / "lakefile.lean").is_file():
            return lean_dir.parent.resolve()
        if (lean_dir / "lakefile.toml").is_file() or (lean_dir / "lakefile.lean").is_file():
            return lean_dir.resolve()
        return lean_dir.resolve() if lean_dir.is_dir() else lean_dir.parent.resolve()
    return repo.resolve()


def strip_lean_comments_and_strings(text: str) -> str:
    """Strip Lean 4 line comments, nested block comments, and string literal bodies while preserving newlines.

    Preserving every `\\n` guarantees 1-based line numbers remain exact for violation reporting.
    """
    n = len(text)
    out: List[str] = []
    i = 0
    block_depth = 0
    in_line_comment = False
    in_string = False

    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
                out.append("\n")
            else:
                out.append(" ")
            i += 1
            continue

        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                out.append("  ")
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                out.append("  ")
                i += 2
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                out.append(" ")
                i += 1
            continue

        if in_string:
            if ch == "\\" and i + 1 < n:
                out.append(" ")
                out.append("\n" if nxt == "\n" else " ")
                i += 2
            elif ch == '"':
                in_string = False
                out.append('"')
                i += 1
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                out.append(" ")
                i += 1
            continue

        # Normal code state
        if ch == "-" and nxt == "-":
            in_line_comment = True
            out.append("  ")
            i += 2
        elif ch == "/" and nxt == "-":
            block_depth = 1
            out.append("  ")
            i += 2
        elif ch == '"':
            in_string = True
            out.append('"')
            i += 1
        else:
            out.append(ch)
            i += 1

    return "".join(out)


def scan_lean_tree(lean_dir: Path) -> Dict[str, Any]:
    """Recursively scan all `*.lean` files under `lean_dir` (skipping `.lake/`).

    Counts `theorem`/`lemma` declarations and detects ANY `sorry`, `admit`, or custom `axiom`
    outside comments and string literals, recording exact `file:line` violations.
    """
    root = lean_dir.resolve()
    if root.is_file() and root.suffix.lower() == ".lean":
        lean_files = [root]
        base = root.parent
    elif root.is_dir():
        lean_files = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d != ".lake")
            for fname in sorted(filenames):
                cand = Path(dirpath) / fname
                if cand.suffix.lower() == ".lean" and cand.is_file():
                    lean_files.append(cand)
        lean_files.sort()
        base = root
    else:
        lean_files = []
        base = root

    theorem_count = 0
    sorry_locations: List[str] = []
    admit_locations: List[str] = []
    custom_axiom_locations: List[str] = []
    violations: List[Dict[str, Any]] = []

    for path in lean_files:
        try:
            rel = str(path.relative_to(base))
        except ValueError:
            rel = path.name
        raw = path.read_text(encoding="utf-8", errors="replace")
        stripped = strip_lean_comments_and_strings(raw)
        theorem_count += len(_THEOREM_RE.findall(stripped))

        for lineno, line in enumerate(stripped.splitlines(), 1):
            loc = f"{rel}:{lineno}"
            if _SORRY_RE.search(line):
                sorry_locations.append(loc)
                violations.append({"kind": "sorry", "file": rel, "line": lineno, "location": loc})
            if _ADMIT_RE.search(line):
                admit_locations.append(loc)
                violations.append({"kind": "admit", "file": rel, "line": lineno, "location": loc})
            if _AXIOM_RE.match(line):
                custom_axiom_locations.append(loc)
                violations.append({"kind": "custom_axiom", "file": rel, "line": lineno, "location": loc})

    clean = (
        len(lean_files) > 0
        and len(sorry_locations) == 0
        and len(admit_locations) == 0
        and len(custom_axiom_locations) == 0
    )
    return {
        "lean_dir": str(root),
        "files": len(lean_files),
        "theorems": theorem_count,
        "sorry_count": len(sorry_locations),
        "admit_count": len(admit_locations),
        "custom_axiom_count": len(custom_axiom_locations),
        "sorry_locations": sorry_locations,
        "admit_locations": admit_locations,
        "custom_axiom_locations": custom_axiom_locations,
        "violations": violations,
        "clean": clean,
    }


def _cmd_requires_lake(lean_cmd: str) -> bool:
    try:
        toks = shlex.split(lean_cmd)
    except ValueError:
        toks = lean_cmd.split()
    return any(Path(t).name == "lake" for t in toks)


def run_lean_check(
    repo: Path,
    fw_dir: Optional[Path],
    cfg: Optional[FrameworkConfig],
    *,
    run_build: bool = True,
    require_lean: bool = False,
    timeout: int = 300,
) -> Tuple[CheckResult, Dict[str, Any]]:
    """Verify Lean 4 proofs for a framework (source scan + optional `lean_cmd` build).

    Returns `(CheckResult, details_dict)`. Never returns `PASS` when Lean is unconfigured
    (returns `NOT_CONFIGURED`, or `FAIL` when `require_lean=True`).
    """
    if cfg is None or (not cfg.lean_cmd and not cfg.lean_dir):
        if require_lean:
            info: Dict[str, Any] = {"configured": False, "status": "FAIL", "reason": "not_configured"}
            return CheckResult("lean_proofs", "FAIL", "Lean 4 verification required but not configured", info), info
        info = {"configured": False, "status": "NOT_CONFIGURED", "reason": "not_configured"}
        return CheckResult("lean_proofs", "NOT_CONFIGURED", "not configured", info), info  # type: ignore[arg-type]

    resolved_dir: Optional[Path] = None
    scan: Dict[str, Any] = {
        "lean_dir": cfg.lean_dir,
        "files": 0,
        "theorems": 0,
        "sorry_count": 0,
        "admit_count": 0,
        "custom_axiom_count": 0,
        "sorry_locations": [],
        "admit_locations": [],
        "custom_axiom_locations": [],
        "violations": [],
        "clean": False,
    }

    if cfg.lean_dir:
        resolved_dir = resolve_lean_dir(repo, fw_dir, cfg.lean_dir)
        if resolved_dir is None or not resolved_dir.exists():
            details = {
                "configured": True,
                "status": "FAIL",
                "reason": "missing_lean_dir",
                "build_ran": False,
                **scan,
            }
            return (
                CheckResult("lean_proofs", "FAIL", f"Configured lean_dir not found: {cfg.lean_dir}", details),
                details,
            )
        scan = scan_lean_tree(resolved_dir)
        if scan["files"] == 0:
            details = {
                "configured": True,
                "status": "FAIL",
                "reason": "no_lean_files",
                "build_ran": False,
                **scan,
            }
            return (
                CheckResult("lean_proofs", "FAIL", f"No .lean files found under {cfg.lean_dir}", details),
                details,
            )
        if scan["sorry_count"] > 0 or scan["admit_count"] > 0 or scan["custom_axiom_count"] > 0:
            parts: List[str] = []
            if scan["sorry_count"] > 0:
                parts.append(f"{scan['sorry_count']} sorry ({', '.join(scan['sorry_locations'][:5])})")
            if scan["admit_count"] > 0:
                parts.append(f"{scan['admit_count']} admit ({', '.join(scan['admit_locations'][:5])})")
            if scan["custom_axiom_count"] > 0:
                parts.append(f"{scan['custom_axiom_count']} custom axiom ({', '.join(scan['custom_axiom_locations'][:5])})")
            msg = "Forbidden Lean 4 proof escape(s) detected: " + "; ".join(parts)
            details = {
                "configured": True,
                "status": "FAIL",
                "reason": "forbidden_proof_escape",
                "build_ran": False,
                **scan,
            }
            return CheckResult("lean_proofs", "FAIL", msg, details), details

    build_ran = False
    lean_cwd_str = ""
    if run_build and cfg.lean_cmd:
        if _cmd_requires_lake(cfg.lean_cmd) and find_lake_binary() is None:
            details = {
                "configured": True,
                "status": "MISSING_EVIDENCE",
                "reason": "missing_lake_binary",
                "lean_cmd": cfg.lean_cmd,
                "build_ran": False,
                **scan,
            }
            return (
                CheckResult(
                    "lean_proofs",
                    "MISSING_EVIDENCE",
                    "Lean 4 `lake` binary not found in PATH or ~/.elan/bin",
                    details,
                ),
                details,
            )

        cwd = resolve_lean_cwd(repo, resolved_dir)
        lean_cwd_str = str(cwd)
        build_ran = True
        try:
            proc = subprocess.run(
                cfg.lean_cmd,
                shell=True,
                cwd=lean_cwd_str,
                env=_lean_subprocess_env(),
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            details = {
                "configured": True,
                "status": "FAIL",
                "reason": "build_timeout",
                "lean_cmd": cfg.lean_cmd,
                "lean_cwd": lean_cwd_str,
                "build_ran": True,
                **scan,
            }
            return (
                CheckResult("lean_proofs", "FAIL", f"Lean build timed out after {timeout}s: {cfg.lean_cmd}", details),
                details,
            )

        combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        if proc.returncode != 0:
            if proc.returncode == 127 and _cmd_requires_lake(cfg.lean_cmd) and find_lake_binary() is None:
                details = {
                    "configured": True,
                    "status": "MISSING_EVIDENCE",
                    "reason": "missing_lake_binary",
                    "lean_cmd": cfg.lean_cmd,
                    "lean_cwd": lean_cwd_str,
                    "build_ran": True,
                    **scan,
                }
                return (
                    CheckResult(
                        "lean_proofs",
                        "MISSING_EVIDENCE",
                        "Lean 4 `lake` binary not found in PATH or ~/.elan/bin",
                        details,
                    ),
                    details,
                )
            tail = " | ".join(ln.strip() for ln in combined.splitlines()[-6:] if ln.strip())
            details = {
                "configured": True,
                "status": "FAIL",
                "reason": "build_failed",
                "exit_code": proc.returncode,
                "lean_cmd": cfg.lean_cmd,
                "lean_cwd": lean_cwd_str,
                "build_ran": True,
                "output_tail": tail[:600],
                **scan,
            }
            return (
                CheckResult(
                    "lean_proofs",
                    "FAIL",
                    f"Lean build failed (exit {proc.returncode}): {tail[:240] or cfg.lean_cmd}",
                    details,
                ),
                details,
            )

        if _SORRY_AX_RE.search(combined):
            details = {
                "configured": True,
                "status": "FAIL",
                "reason": "sorry_ax_detected",
                "exit_code": proc.returncode,
                "lean_cmd": cfg.lean_cmd,
                "lean_cwd": lean_cwd_str,
                "build_ran": True,
                "output_tail": combined[-600:],
                **scan,
            }
            return (
                CheckResult(
                    "lean_proofs",
                    "FAIL",
                    "Lean build output reports `sorryAx` / `sorry` axiom usage",
                    details,
                ),
                details,
            )

    details = {
        "configured": True,
        "status": "PASS",
        "lean_cmd": cfg.lean_cmd,
        "lean_cwd": lean_cwd_str,
        "build_ran": build_ran,
        **scan,
    }
    if cfg.lean_dir:
        if build_ran:
            detail_msg = f"{scan['theorems']} Lean 4 theorems verified across {scan['files']} files (0 sorry)"
        else:
            detail_msg = f"{scan['theorems']} Lean 4 theorem declarations scanned across {scan['files']} files (not built; 0 sorry)"
    else:
        detail_msg = f"Lean 4 build passed ({cfg.lean_cmd}, 0 sorryAx)"
    return CheckResult("lean_proofs", "PASS", detail_msg, details), details
