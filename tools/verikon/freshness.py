"""Content-addressed artifact freshness, build stamps, and Verus/rustc diagnostic parsing.

Never relies on file `mtime` (which breaks on `git checkout`, `tar`, clock skew, or `touch`).
Instead hashes sorted `(rel_path, sha256)` over declared Verus/Rust build inputs, expected
native/generated outputs, and recipe strings into a local gitignored stamp file under
`.hepqual_cache/stamps/<fw>.json`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .config import FrameworkConfig

_DEFAULT_INPUT_GLOBS = (
    "verus/src/**/*.rs",
    "verus/build.sh",
    "verus/Cargo.toml",
    "verus/Cargo.lock",
    "verus/vendor/verus_hep_ir/src/**/*.rs",
    "verus/vendor/verus_hep_ir/build.sh",
    "verus_jax/src/**/*.rs",
    "verus_jax/build.sh",
    "verus_jax/Cargo.toml",
    "verus_jax/Cargo.lock",
    "verus_jax/vendor/verus_hep_ir/src/**/*.rs",
    "verus_jax/vendor/verus_hep_ir/build.sh",
    "src/**/*.rs",
    "build.sh",
    "Cargo.toml",
    "Cargo.lock",
)

_LIBEXT = "dylib" if sys.platform == "darwin" else "so"


def cache_root(repo: Path) -> Path:
    return (repo / ".hepqual_cache").resolve()


def stamp_path(repo: Path, framework: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", framework):
        raise ValueError(f"Unsafe framework identifier for stamp path: {framework!r}")
    base = (cache_root(repo) / "stamps").resolve()
    cand = (base / f"{framework}.json").resolve()
    if not cand.is_relative_to(base):
        raise ValueError(f"Stamp path escapes cache directory: {cand}")
    return cand


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _discover_inputs(fw_dir: Path, cfg: FrameworkConfig) -> List[Path]:
    globs = cfg.build_inputs if cfg.build_inputs else _DEFAULT_INPUT_GLOBS
    found: Dict[str, Path] = {}
    for pat in globs:
        for p in fw_dir.glob(pat):
            if p.is_file() and "target" not in p.relative_to(fw_dir).parts:
                rel = p.relative_to(fw_dir).as_posix()
                found[rel] = p
    # Include sibling shared `verus_hep_ir` crate in monorepo layouts for JAX-IR frameworks
    shared_ir = fw_dir.parent / "verus_hep_ir"
    if cfg.kernels_file and (shared_ir / "src").is_dir():
        for pat in ("src/**/*.rs", "build.sh"):
            for p in shared_ir.glob(pat):
                if p.is_file():
                    rel = f"../verus_hep_ir/{p.relative_to(shared_ir).as_posix()}"
                    found[rel] = p
    return [found[k] for k in sorted(found)]


def _discover_outputs(fw_dir: Path, cfg: FrameworkConfig) -> Tuple[Dict[str, str], List[str]]:
    """Hash expected native binaries and generated kernel files; return `(hashes, missing_patterns)`."""
    hashes: Dict[str, str] = {}
    missing: List[str] = []

    if cfg.kernels_file:
        kp = fw_dir / cfg.kernels_file
        if kp.is_file():
            hashes[kp.relative_to(fw_dir).as_posix()] = _sha256_file(kp)
        else:
            missing.append(cfg.kernels_file)

    if cfg.native_glob:
        pats = [p.strip().replace("{libext}", _LIBEXT) for p in cfg.native_glob.split(",") if p.strip()]
        # Platform-aware native glob: on Linux ignore .dylib if .so matches, and vice versa.
        matched_any = False
        for pat in pats:
            if "/" in pat:
                cand = fw_dir / pat
                if cand.is_file():
                    hashes[cand.relative_to(fw_dir).as_posix()] = _sha256_file(cand)
                    matched_any = True
            else:
                hits = sorted(
                    p for p in fw_dir.rglob(pat) if p.is_file() and "target" not in p.relative_to(fw_dir).parts
                )
                for h in hits:
                    hashes[h.relative_to(fw_dir).as_posix()] = _sha256_file(h)
                    matched_any = True
        if not matched_any:
            missing.append(cfg.native_glob)
    return hashes, missing


def _hash_inputs(fw_dir: Path, files: Sequence[Path]) -> str:
    h = hashlib.sha256()
    for p in files:
        rel = p.relative_to(fw_dir).as_posix()
        h.update(f"{rel}\0".encode("utf-8"))
        h.update(_sha256_file(p).encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


def _recipe_sha256(cfg: FrameworkConfig) -> str:
    payload = json.dumps(
        {
            "build_cmd": cfg.build_cmd,
            "kernels_file": cfg.kernels_file,
            "native_glob": cfg.native_glob,
            "platform": sys.platform,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class FreshnessReport:
    framework: str
    fresh: bool
    reason: str
    input_sha256: str
    recipe_sha256: str
    n_inputs: int
    outputs: Dict[str, str] = field(default_factory=dict)
    missing_outputs: Tuple[str, ...] = ()
    stamp_file: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def check_freshness(repo: Path, cfg: FrameworkConfig) -> FreshnessReport:
    """Determine content-addressed freshness of `cfg`'s Verus/Rust build without using `mtime`."""
    fw_dir = cfg.root_dir(repo)
    sp = stamp_path(repo, cfg.name)
    inputs = _discover_inputs(fw_dir, cfg)
    in_sha = _hash_inputs(fw_dir, inputs)
    rec_sha = _recipe_sha256(cfg)
    outputs, missing = _discover_outputs(fw_dir, cfg)

    if not cfg.build_cmd:
        if missing:
            return FreshnessReport(
                framework=cfg.name,
                fresh=False,
                reason=f"missing declared output(s) with no build_cmd: {', '.join(missing)}",
                input_sha256=in_sha,
                recipe_sha256=rec_sha,
                n_inputs=len(inputs),
                outputs=outputs,
                missing_outputs=tuple(missing),
                stamp_file=str(sp),
            )
        return FreshnessReport(
            framework=cfg.name,
            fresh=True,
            reason="no build_cmd declared",
            input_sha256=in_sha,
            recipe_sha256=rec_sha,
            n_inputs=len(inputs),
            outputs=outputs,
            missing_outputs=tuple(missing),
            stamp_file=str(sp),
        )

    if len(inputs) == 0:
        return FreshnessReport(
            framework=cfg.name,
            fresh=False,
            reason="build_cmd declared but zero build inputs matched (configure build_inputs in hepqual.toml)",
            input_sha256=in_sha,
            recipe_sha256=rec_sha,
            n_inputs=0,
            outputs=outputs,
            missing_outputs=tuple(missing),
            stamp_file=str(sp),
        )

    if missing:
        return FreshnessReport(
            framework=cfg.name,
            fresh=False,
            reason=f"missing build output(s): {', '.join(missing)}",
            input_sha256=in_sha,
            recipe_sha256=rec_sha,
            n_inputs=len(inputs),
            outputs=outputs,
            missing_outputs=tuple(missing),
            stamp_file=str(sp),
        )

    if not sp.is_file():
        return FreshnessReport(
            framework=cfg.name,
            fresh=False,
            reason="no local build stamp (fresh checkout or never built)",
            input_sha256=in_sha,
            recipe_sha256=rec_sha,
            n_inputs=len(inputs),
            outputs=outputs,
            missing_outputs=(),
            stamp_file=str(sp),
        )

    try:
        st = json.loads(sp.read_text(encoding="utf-8"))
    except Exception:
        return FreshnessReport(
            framework=cfg.name,
            fresh=False,
            reason="corrupt build stamp",
            input_sha256=in_sha,
            recipe_sha256=rec_sha,
            n_inputs=len(inputs),
            outputs=outputs,
            missing_outputs=(),
            stamp_file=str(sp),
        )

    if not st.get("verified"):
        return FreshnessReport(cfg.name, False, "previous build stamp was not verified", in_sha, rec_sha, len(inputs), outputs, (), str(sp))
    if st.get("input_sha256") != in_sha:
        return FreshnessReport(cfg.name, False, "Verus/Rust build inputs changed (content sha256 mismatch)", in_sha, rec_sha, len(inputs), outputs, (), str(sp))
    if st.get("recipe_sha256") != rec_sha:
        return FreshnessReport(cfg.name, False, "build recipe changed", in_sha, rec_sha, len(inputs), outputs, (), str(sp))
    if st.get("outputs") != outputs:
        return FreshnessReport(cfg.name, False, "build output binary/generated file changed or replaced (content sha256 mismatch)", in_sha, rec_sha, len(inputs), outputs, (), str(sp))

    return FreshnessReport(
        framework=cfg.name,
        fresh=True,
        reason="content-addressed stamp matches inputs and outputs",
        input_sha256=in_sha,
        recipe_sha256=rec_sha,
        n_inputs=len(inputs),
        outputs=outputs,
        missing_outputs=(),
        stamp_file=str(sp),
    )


def write_fresh_stamp(repo: Path, cfg: FrameworkConfig, *, expected_input_sha256: Optional[str] = None) -> FreshnessReport:
    """Compute and atomically publish a verified build stamp after a passing `build_cmd`."""
    import tempfile as _tempfile

    fw_dir = cfg.root_dir(repo)
    sp = stamp_path(repo, cfg.name)
    inputs = _discover_inputs(fw_dir, cfg)
    in_sha = _hash_inputs(fw_dir, inputs)
    rec_sha = _recipe_sha256(cfg)
    outputs, missing = _discover_outputs(fw_dir, cfg)
    if len(inputs) == 0:
        return FreshnessReport(cfg.name, False, "build succeeded but zero build inputs matched; cannot certify freshness", in_sha, rec_sha, 0, outputs, tuple(missing), str(sp))
    if expected_input_sha256 is not None and in_sha != expected_input_sha256:
        return FreshnessReport(cfg.name, False, "build inputs changed during build; refusing to publish stamp", in_sha, rec_sha, len(inputs), outputs, tuple(missing), str(sp))
    if missing:
        return FreshnessReport(cfg.name, False, f"build succeeded but outputs still missing: {', '.join(missing)}", in_sha, rec_sha, len(inputs), outputs, tuple(missing), str(sp))
    sp.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": 1,
        "framework": cfg.name,
        "input_sha256": in_sha,
        "recipe_sha256": rec_sha,
        "platform": sys.platform,
        "outputs": outputs,
        "verified": True,
    }
    fd, tmp_name = _tempfile.mkstemp(prefix=f".{cfg.name}_", suffix=".json.tmp", dir=str(sp.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        os.replace(tmp_name, sp)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return FreshnessReport(cfg.name, True, "stamp updated after verified build", in_sha, rec_sha, len(inputs), outputs, (), str(sp))


def invalidate_stamp(repo: Path, framework: str) -> None:
    sp = stamp_path(repo, framework)
    if sp.is_file():
        try:
            sp.unlink()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Multi-line Verus / rustc / generated-drift diagnostic parser
# ---------------------------------------------------------------------------

_ERR_HEAD_RE = re.compile(r"^error(?:\[(E\d+)\])?:\s*(.+)$")
_LOC_RE = re.compile(r"^\s*-->\s+(.+?):(\d+):(\d+)\s*$")
_FN_RE = re.compile(r"\bfn\s+([A-Za-z_][A-Za-z0-9_]*)\b")


def _classify_verus_error(msg: str) -> str:
    low = msg.lower()
    if "precondition not satisfied" in low:
        return "VERUS_PRECONDITION"
    if "postcondition not satisfied" in low:
        return "VERUS_POSTCONDITION"
    if "assertion failed" in low or "invariant" in low:
        return "VERUS_ASSERTION"
    if "arithmetic underflow" in low or "arithmetic overflow" in low:
        return "VERUS_ARITHMETIC"
    if "drift" in low or "differs from generated" in low or "out of sync" in low:
        return "GENERATED_DRIFT"
    return "RUSTC_ERROR"


def parse_verus_diagnostics(
    log_text: str,
    *,
    framework: str,
    build_cmd: str,
    generate_cmd: str = "",
    log_path: str = "",
) -> List[Dict[str, Any]]:
    """Parse full multi-line Verus/rustc build logs into structured agent-actionable diagnostics."""
    lines = log_text.splitlines()
    diags: List[Dict[str, Any]] = []
    i = 0
    while i < len(lines):
        m = _ERR_HEAD_RE.match(lines[i].strip())
        if not m:
            i += 1
            continue
        err_code_rust, msg = m.group(1), m.group(2).strip()
        if msg.startswith("aborting due to") or msg.startswith("could not compile"):
            i += 1
            continue
        code = _classify_verus_error(msg)
        primary: Optional[Dict[str, Any]] = None
        related: List[Dict[str, Any]] = []
        assertion_lines: List[str] = []
        fn_hint = ""
        j = i + 1
        while j < len(lines):
            raw_l = lines[j]
            if _ERR_HEAD_RE.match(raw_l.strip()) or raw_l.startswith("verification results::"):
                break
            mloc = _LOC_RE.match(raw_l)
            if mloc:
                loc = {"path": mloc.group(1), "line": int(mloc.group(2)), "column": int(mloc.group(3))}
                if primary is None:
                    primary = loc
                else:
                    related.append({**loc, "role": "related"})
            elif "|" in raw_l:
                rhs = raw_l.split("|", 1)[1].strip()
                if rhs and not set(rhs).issubset({"^", "-", "~", " "}):
                    mfn = _FN_RE.search(rhs)
                    if mfn and not fn_hint:
                        fn_hint = mfn.group(1)
                    if len(assertion_lines) < 3 and not rhs.startswith("failed ") and not rhs.startswith("at the end"):
                        assertion_lines.append(rhs)
            j += 1

        repair: Dict[str, Any] = {
            "kind": "edit_source",
            "argv": None,
            "forbidden_fixes": [
                "Do not insert assume(), admit(), or #[verifier::external_body] to bypass a proof.",
                "Do not weaken requires/ensures clauses without domain-physicist sign-off.",
            ],
        }
        if code == "GENERATED_DRIFT" and generate_cmd:
            repair = {
                "kind": "auto_command",
                "argv": shlex.split(generate_cmd),
                "forbidden_fixes": ["Never hand-edit generated _verified_kernels.py directly."],
            }

        repro_argv = shlex.split(build_cmd) if build_cmd else []
        diags.append({
            "code": code if not err_code_rust else f"{code}:{err_code_rust}",
            "framework": framework,
            "step": "verus_build",
            "message": msg,
            "primary": primary,
            "related": related[:3],
            "assertion": " | ".join(assertion_lines) if assertion_lines else "",
            "verify_function_hint": fn_hint or None,
            "reproduce": {"cwd": ".", "argv": repro_argv},
            "repair": repair,
            "log": log_path,
        })
        i = j

    if not diags:
        # Check for generated-code drift message without `error:` prefix
        low = log_text.lower()
        is_drift = ("drift" in low or "out of sync" in low or "differ" in low) and "_verified_" in low
        code = "GENERATED_DRIFT" if is_drift else "BUILD_FAILED"
        tail = "\n".join(lines[-20:]).strip()
        repair = (
            {"kind": "auto_command", "argv": shlex.split(generate_cmd), "forbidden_fixes": ["Never hand-edit generated files."]}
            if (is_drift and generate_cmd)
            else {"kind": "edit_source", "argv": None, "forbidden_fixes": ["Do not bypass Verus checks."]}
        )
        diags.append({
            "code": code,
            "framework": framework,
            "step": "verus_build",
            "message": tail.splitlines()[-1] if tail else "Verus/Rust build failed",
            "primary": None,
            "related": [],
            "assertion": "",
            "verify_function_hint": None,
            "reproduce": {"cwd": ".", "argv": shlex.split(build_cmd) if build_cmd else []},
            "repair": repair,
            "log": log_path,
        })
    return diags


@dataclass(frozen=True)
class BuildRunResult:
    verdict: str  # "PASS" | "FAIL" | "ERROR"
    rebuilt: bool
    freshness: FreshnessReport
    detail: str
    log_path: str = ""
    diagnostics: Tuple[Dict[str, Any], ...] = ()


def ensure_fresh_build(
    repo: Path,
    cfg: FrameworkConfig,
    *,
    mode: str = "auto",  # "auto" | "force" | "never"
    log_dir: Optional[Path] = None,
) -> BuildRunResult:
    """Enforce content-addressed build freshness cleanly for `check` and `doctor`."""
    rep = check_freshness(repo, cfg)
    if not cfg.build_cmd:
        return BuildRunResult("PASS", False, rep, "No build_cmd declared")
    if mode == "auto" and rep.fresh:
        return BuildRunResult("PASS", False, rep, f"Fresh ({rep.reason})")
    if mode == "never":
        if rep.fresh:
            return BuildRunResult("PASS", False, rep, f"Fresh ({rep.reason})")
        diag = {
            "code": "STALE_ARTIFACT",
            "framework": cfg.name,
            "step": "verus_build",
            "message": f"Build artifact for '{cfg.name}' is stale: {rep.reason}",
            "primary": None,
            "related": [],
            "assertion": "",
            "reproduce": {"cwd": ".", "argv": shlex.split(cfg.build_cmd)},
            "repair": {"kind": "auto_command", "argv": shlex.split(cfg.build_cmd), "forbidden_fixes": ["Do not skip rebuilding stale native/generated artifacts."]},
            "log": "",
        }
        return BuildRunResult("FAIL", False, rep, f"Stale artifact ({rep.reason}); rebuild required", "", (diag,))

    # Invalidate stamp BEFORE executing build so half-failed builds never appear fresh!
    invalidate_stamp(repo, cfg.name)
    fw_dir = cfg.root_dir(repo)
    pre_inputs = _discover_inputs(fw_dir, cfg)
    pre_in_sha = _hash_inputs(fw_dir, pre_inputs)
    proc = subprocess.run(cfg.build_cmd, shell=True, cwd=str(repo), capture_output=True, text=True, check=False)
    combined = (proc.stdout or "") + ("\n" if proc.stdout and proc.stderr else "") + (proc.stderr or "")
    lp_str = ""
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        lp = log_dir / f"{cfg.name}.build.log"
        lp.write_text(combined, encoding="utf-8")
        lp_str = str(lp)

    if proc.returncode != 0:
        diags = parse_verus_diagnostics(
            combined,
            framework=cfg.name,
            build_cmd=cfg.build_cmd,
            generate_cmd=cfg.generate_cmd,
            log_path=lp_str,
        )
        first_msg = diags[0]["message"] if diags else f"Build exited {proc.returncode}"
        return BuildRunResult(
            "FAIL",
            True,
            check_freshness(repo, cfg),
            f"Build failed (exit {proc.returncode}): {first_msg}",
            lp_str,
            tuple(diags),
        )

    new_rep = write_fresh_stamp(repo, cfg, expected_input_sha256=pre_in_sha)
    if not new_rep.fresh:
        diag = {
            "code": "MISSING_BUILD_OUTPUT",
            "framework": cfg.name,
            "step": "verus_build",
            "message": new_rep.reason,
            "primary": None,
            "related": [],
            "assertion": "",
            "reproduce": {"cwd": ".", "argv": shlex.split(cfg.build_cmd)},
            "repair": {"kind": "edit_source", "argv": None, "forbidden_fixes": []},
            "log": lp_str,
        }
        return BuildRunResult("FAIL", True, new_rep, new_rep.reason, lp_str, (diag,))

    return BuildRunResult("PASS", True, new_rep, "Verus proofs & native build succeeded", lp_str, ())
