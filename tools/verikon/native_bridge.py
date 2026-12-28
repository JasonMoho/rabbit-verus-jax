"""Fail-closed bridge from Python `verikon` to the Verus-verified native `verikon` binary.

Discovers a compiled Verus-verified `verikon` executable (`VERIKON_NATIVE_BIN`, repo
`engine/verikon_cli/build/verikon`, standalone `crates/verikon_cli/build/verikon`,
`~/.local/bin/verikon`, or `PATH`) and exposes explicit 4-state helpers for PTX auditing,
SHA-256 hashing, PR review, and diff-coverage intersection:

- ``unavailable``: native binary is disabled (`VERIKON_DISABLE_NATIVE=1`) or not installed.
- ``ok``: native binary ran, passed strict schema/exit-code validation, and returned PASS.
- ``rejected``: native binary ran, passed strict schema/exit-code validation, and returned FAIL.
- ``error``: native binary crashed, timed out, exited unexpectedly, failed hash/version
  validation, or returned malformed/incomplete JSON. Callers MUST fail closed and never
  silently fall back to Python on ``error``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple


_PKG_ROOT = Path(__file__).resolve().parent.parent

# Strict version banner emitted by `engine/verikon_cli`: e.g. "verikon 0.9.0-verus"
_VERSION_BANNER_RE = re.compile(
    r"^verikon\s+(\d+)\.(\d+)\.(\d+)(?:[.-][A-Za-z0-9._-]+)?-verus$"
)
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

# Compatible native major versions (0.x and 1.x series)
_SUPPORTED_MAJORS = (0, 1)

NativeStatus = Literal["unavailable", "ok", "rejected", "error"]


class NativeBridgeError(RuntimeError):
    """Raised when a discovered native `verikon` binary crashes, times out, or emits invalid output."""


@dataclass(frozen=True)
class NativeBridgeResult:
    """Explicit 4-state outcome of a native `verikon` CLI invocation."""

    status: NativeStatus
    data: Optional[Dict[str, Any]] = None
    returncode: Optional[int] = None
    binary: Optional[Path] = None
    version: Optional[str] = None
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    @property
    def unavailable(self) -> bool:
        return self.status == "unavailable"

    @property
    def rejected(self) -> bool:
        return self.status == "rejected"

    @property
    def is_error(self) -> bool:
        return self.status == "error"


def _native_disabled() -> bool:
    return os.environ.get("VERIKON_DISABLE_NATIVE", "").strip().lower() in ("1", "true", "yes")


def _verify_binary_sha256(path: Path) -> Optional[str]:
    """If `VERIKON_NATIVE_SHA256` is configured, verify `path` matches it; return error or None."""
    expected = os.environ.get("VERIKON_NATIVE_SHA256", "").strip().lower()
    if not expected:
        return None
    if not _SHA256_HEX_RE.match(expected):
        return f"Invalid VERIKON_NATIVE_SHA256 format (expected 64 lowercase hex chars): {expected!r}"
    try:
        actual = hashlib.sha256(path.read_bytes()).hexdigest().lower()
    except OSError as exc:
        return f"Could not hash native binary {path}: {exc}"
    if actual != expected:
        return f"Native binary SHA-256 mismatch for {path}: expected {expected}, got {actual}"
    return None


def _probe_candidate(
    rp: Path,
    *,
    timeout: float = 3.0,
) -> Tuple[Optional[str], Optional[str]]:
    """Probe a candidate executable with `--version` and optional hash pin.

    Returns `(version_banner, error_reason)`. Exactly one is non-None.
    """
    hash_err = _verify_binary_sha256(rp)
    if hash_err is not None:
        return None, hash_err
    try:
        out = subprocess.run(
            [str(rp), "--version"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return None, f"Native binary {rp} timed out during --version check after {timeout}s"
    except OSError as exc:
        return None, f"Failed to execute native binary {rp}: {exc}"

    if out.returncode != 0:
        return None, f"Native binary {rp} --version exited with code {out.returncode}"

    lines = [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
    if len(lines) != 1:
        return None, f"Native binary {rp} --version returned unexpected output: {out.stdout!r}"
    banner = lines[0]
    m = _VERSION_BANNER_RE.match(banner)
    if not m:
        return None, f"Native binary {rp} --version banner rejected: {banner!r}"
    major = int(m.group(1))
    if major not in _SUPPORTED_MAJORS:
        return None, f"Native binary {rp} has incompatible major version {major} ({banner!r})"
    return banner, None


def _discover_with_diagnostics(
    *,
    timeout: float = 3.0,
) -> Tuple[Optional[Path], Optional[str], Optional[str], List[str]]:
    """Internal discovery returning `(path, version_banner, fatal_error, probe_notes)`.

    - `fatal_error` is non-None when an explicit `VERIKON_NATIVE_BIN`, a `VERIKON_NATIVE_SHA256`
      pin, a version-probe timeout, or a repo-local compiled native binary fails verification.
    - `probe_notes` preserves actionable diagnostics for any rejected auto-discovered candidates
      so callers can surface them on `NativeBridgeResult.error` even when status is `unavailable`.
    """
    if _native_disabled():
        return None, None, None, []

    env_bin = os.environ.get("VERIKON_NATIVE_BIN", "").strip()
    if env_bin:
        cand = Path(env_bin)
        try:
            rp = cand.resolve()
        except OSError as exc:
            err = f"Configured VERIKON_NATIVE_BIN {env_bin!r} could not be resolved: {exc}"
            return None, None, err, [err]
        if not rp.is_file() or not os.access(rp, os.X_OK):
            err = f"Configured VERIKON_NATIVE_BIN is not an executable file: {rp}"
            return None, None, err, [err]
        banner, err = _probe_candidate(rp, timeout=timeout)
        if err is not None:
            return None, None, err, [err]
        return rp, banner, None, []

    repo_native_candidates = [
        _PKG_ROOT / "engine" / "verikon_cli" / "build" / "verikon",
        _PKG_ROOT / "crates" / "verikon_cli" / "build" / "verikon",
    ]
    repo_native_resolved = set()
    for rnc in repo_native_candidates:
        try:
            repo_native_resolved.add(rnc.resolve())
        except OSError:
            pass

    candidates: List[Path] = [
        *repo_native_candidates,
        Path.home() / ".local" / "bin" / "verikon",
    ]
    which_bin = shutil.which("verikon")
    if which_bin:
        candidates.append(Path(which_bin))

    seen = set()
    fatal_errors: List[str] = []
    probe_notes: List[str] = []
    for cand in candidates:
        try:
            rp = cand.resolve()
        except OSError:
            continue
        if rp in seen or not rp.is_file() or not os.access(rp, os.X_OK):
            continue
        seen.add(rp)
        banner, err = _probe_candidate(rp, timeout=timeout)
        if banner is not None:
            return rp, banner, None, []
        if err:
            probe_notes.append(err)
            if "SHA-256" in err or "timed out" in err or rp in repo_native_resolved:
                fatal_errors.append(err)

    if fatal_errors:
        return None, None, "; ".join(fatal_errors), probe_notes
    return None, None, None, probe_notes


def discover_native_verikon_bin(
    *,
    timeout: float = 3.0,
) -> Tuple[Optional[Path], Optional[str], Optional[str]]:
    """Discover a verified native `verikon` binary.

    Returns `(path, version_banner, fatal_error)`:
    - `(Path, banner, None)` when a valid verified native binary is found.
    - `(None, None, None)` when native execution is disabled or no binary is installed.
    - `(None, None, reason)` when `VERIKON_NATIVE_BIN`, a hash pin, a probe timeout, or a
      repo-local native binary failed verification.
    """
    rp, banner, fatal_err, _ = _discover_with_diagnostics(timeout=timeout)
    return rp, banner, fatal_err


def find_native_verikon_bin(*, timeout: float = 3.0) -> Optional[Path]:
    """Return the path to a verified native `verikon` binary, or `None` if unavailable/invalid.

    Never raises `subprocess.TimeoutExpired` or `OSError` during discovery.
    """
    rp, _, _ = discover_native_verikon_bin(timeout=timeout)
    return rp


def _run_native_json(
    cmd: Sequence[str],
    *,
    bin_path: Path,
    version: Optional[str],
    allowed_exit_codes: Sequence[int] = (0, 1),
    cwd: Optional[Path] = None,
    timeout: float = 30.0,
) -> Tuple[Optional[Dict[str, Any]], Optional[int], Optional[str]]:
    """Run native binary and parse a JSON object, failing closed on crash/timeout/bad JSON."""
    try:
        proc = subprocess.run(
            list(cmd),
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return None, None, f"Native binary {bin_path} timed out after {timeout}s running {cmd[1:]!r}"
    except OSError as exc:
        return None, None, f"Failed to execute native binary {bin_path}: {exc}"

    if proc.returncode < 0:
        return (
            None,
            proc.returncode,
            f"Native binary {bin_path} terminated by signal {-proc.returncode}: {proc.stderr.strip()[:240]}",
        )
    if proc.returncode not in allowed_exit_codes:
        return (
            None,
            proc.returncode,
            f"Native binary {bin_path} exited unexpectedly with code {proc.returncode}: {proc.stderr.strip()[:240]}",
        )

    raw = proc.stdout.strip()
    if not raw:
        return None, proc.returncode, f"Native binary {bin_path} produced empty stdout (rc={proc.returncode})"
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        return (
            None,
            proc.returncode,
            f"Native binary {bin_path} emitted malformed JSON (rc={proc.returncode}): {exc}",
        )
    if not isinstance(data, dict):
        return None, proc.returncode, f"Native binary {bin_path} JSON root is not an object"
    if data.get("engine") != "verus-native":
        return (
            None,
            proc.returncode,
            f"Native binary {bin_path} reported unexpected engine={data.get('engine')!r} (expected 'verus-native')",
        )
    return data, proc.returncode, None


def _normalize_path_key(p: str | Path) -> str:
    try:
        return str(Path(p).resolve())
    except OSError:
        return str(Path(p))


_PTX_VIOLATION_COUNTER_KEYS = (
    "structural_errors",
    "f32_ops",
    "cvt_f32_f64_ops",
    "tf32_ops",
    "approx_ops",
    "ftz_ops",
    "local_bytes",
    "local_mem_ops",
    "predicated_barrier_ops",
    "barrier_after_early_exit_ops",
    "unguarded_store_kernels",
    "n_violations",
)


def native_audit_ptx_files_checked(
    paths: Sequence[Path],
    *,
    timeout: float = 30.0,
    discovery_timeout: float = 3.0,
) -> NativeBridgeResult:
    """Run the Verus-verified PTX guard with explicit 4-state reporting and schema checks."""
    if not paths:
        return NativeBridgeResult(status="error", error="No PTX paths provided to native_audit_ptx_files")

    bin_path, version, disc_err, probe_notes = _discover_with_diagnostics(timeout=discovery_timeout)
    if disc_err is not None:
        return NativeBridgeResult(status="error", error=disc_err)
    if bin_path is None:
        return NativeBridgeResult(status="unavailable", error="; ".join(probe_notes))

    req_paths = [Path(p) for p in paths]
    cmd = [str(bin_path), "guard", "--ptx", *[str(p) for p in req_paths], "--json"]
    data, rc, err = _run_native_json(
        cmd,
        bin_path=bin_path,
        version=version,
        allowed_exit_codes=(0, 1),
        timeout=timeout,
    )
    if err is not None or data is None:
        return NativeBridgeResult(
            status="error",
            returncode=rc,
            binary=bin_path,
            version=version,
            error=err or "Unknown native PTX bridge error",
        )

    # Strict schema and cardinality validation
    schema = data.get("schema")
    if isinstance(schema, bool) or schema != 1:
        return NativeBridgeResult(
            status="error",
            returncode=rc,
            binary=bin_path,
            version=version,
            error=f"Unsupported native PTX report schema: {schema!r}",
        )
    passed = data.get("pass")
    if not isinstance(passed, bool):
        return NativeBridgeResult(
            status="error",
            returncode=rc,
            binary=bin_path,
            version=version,
            error=f"Native PTX report missing boolean 'pass' field: {passed!r}",
        )
    if (rc == 0 and not passed) or (rc == 1 and passed):
        return NativeBridgeResult(
            status="error",
            returncode=rc,
            binary=bin_path,
            version=version,
            error=f"Native PTX report inconsistent exit code rc={rc} vs pass={passed}",
        )
    top_verdict = data.get("verdict")
    if isinstance(top_verdict, str):
        if (passed and top_verdict != "PASS") or (not passed and top_verdict == "PASS"):
            return NativeBridgeResult(
                status="error",
                returncode=rc,
                binary=bin_path,
                version=version,
                error=f"Native PTX report inconsistent verdict={top_verdict!r} vs pass={passed}",
            )

    ptx_entries = data.get("ptx")
    if not isinstance(ptx_entries, list):
        return NativeBridgeResult(
            status="error",
            returncode=rc,
            binary=bin_path,
            version=version,
            error="Native PTX report missing list 'ptx'",
        )
    if len(ptx_entries) != len(req_paths):
        return NativeBridgeResult(
            status="error",
            returncode=rc,
            binary=bin_path,
            version=version,
            error=(
                f"Native PTX report cardinality mismatch: requested {len(req_paths)} file(s), "
                f"got {len(ptx_entries)} report(s)"
            ),
        )

    expected_keys = [_normalize_path_key(p) for p in req_paths]
    reported_keys: List[str] = []
    any_entry_failed = False
    for idx, entry in enumerate(ptx_entries):
        if not isinstance(entry, dict):
            return NativeBridgeResult(
                status="error",
                returncode=rc,
                binary=bin_path,
                version=version,
                error=f"Native PTX report entry[{idx}] is not an object",
            )
        epass = entry.get("pass")
        ekernels = entry.get("n_kernels")
        epath = entry.get("path")
        if (
            not isinstance(epass, bool)
            or isinstance(ekernels, bool)
            or not isinstance(ekernels, int)
            or ekernels < 0
            or not isinstance(epath, str)
            or not epath
        ):
            return NativeBridgeResult(
                status="error",
                returncode=rc,
                binary=bin_path,
                version=version,
                error=f"Native PTX report entry[{idx}] failed schema validation",
            )
        if epass and ekernels <= 0:
            return NativeBridgeResult(
                status="error",
                returncode=rc,
                binary=bin_path,
                version=version,
                error=(
                    f"Native PTX report entry[{idx}] ({epath}) claims pass=true with "
                    f"n_kernels={ekernels} (expected > 0)"
                ),
            )
        present_counters = 0
        positive_counters: List[str] = []
        for ck in _PTX_VIOLATION_COUNTER_KEYS:
            if ck not in entry:
                continue
            val = entry[ck]
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                return NativeBridgeResult(
                    status="error",
                    returncode=rc,
                    binary=bin_path,
                    version=version,
                    error=f"Native PTX report entry[{idx}] ({epath}) has invalid counter {ck}={val!r}",
                )
            present_counters += 1
            if val > 0:
                positive_counters.append(f"{ck}={val}")
        if epass and positive_counters:
            return NativeBridgeResult(
                status="error",
                returncode=rc,
                binary=bin_path,
                version=version,
                error=(
                    f"Native PTX report entry[{idx}] ({epath}) claims pass=true despite "
                    f"non-zero violation counter(s): {', '.join(positive_counters)}"
                ),
            )
        if not epass:
            any_entry_failed = True
            if ekernels > 0 and present_counters >= 10 and not positive_counters:
                return NativeBridgeResult(
                    status="error",
                    returncode=rc,
                    binary=bin_path,
                    version=version,
                    error=(
                        f"Native PTX report entry[{idx}] ({epath}) claims pass=false with "
                        f"n_kernels={ekernels} and all violation counters zero"
                    ),
                )
        if passed and not epass:
            return NativeBridgeResult(
                status="error",
                returncode=rc,
                binary=bin_path,
                version=version,
                error=f"Native PTX report top-level pass=true contradicts failing entry[{idx}] ({epath})",
            )
        reported_keys.append(_normalize_path_key(epath))

    if not passed and not any_entry_failed:
        return NativeBridgeResult(
            status="error",
            returncode=rc,
            binary=bin_path,
            version=version,
            error="Native PTX report top-level pass=false contradicts all-passing entries",
        )

    if sorted(reported_keys) != sorted(expected_keys):
        return NativeBridgeResult(
            status="error",
            returncode=rc,
            binary=bin_path,
            version=version,
            error=(
                f"Native PTX report paths mismatch: expected {expected_keys}, got {reported_keys}"
            ),
        )

    return NativeBridgeResult(
        status="ok" if passed else "rejected",
        data=data,
        returncode=rc,
        binary=bin_path,
        version=version,
    )


def native_audit_ptx_files(
    paths: Sequence[Path],
    *,
    timeout: float = 30.0,
) -> Optional[Dict[str, Any]]:
    """Run the formally verified Verus PTX guard on `paths`.

    Returns `None` ONLY when no native binary is available. Raises `NativeBridgeError` if a
    discovered native binary crashes, times out, or emits invalid/incomplete JSON.
    """
    res = native_audit_ptx_files_checked(paths, timeout=timeout)
    if res.unavailable:
        return None
    if res.is_error:
        raise NativeBridgeError(res.error)
    return res.data


def native_sha256_file_checked(
    path: Path,
    *,
    timeout: float = 30.0,
    discovery_timeout: float = 3.0,
) -> NativeBridgeResult:
    """Compute SHA-256 of `path` using the formally verified Verus `sha256.rs` core."""
    bin_path, version, disc_err, probe_notes = _discover_with_diagnostics(timeout=discovery_timeout)
    if disc_err is not None:
        return NativeBridgeResult(status="error", error=disc_err)
    if bin_path is None:
        return NativeBridgeResult(status="unavailable", error="; ".join(probe_notes))

    cmd = [str(bin_path), "hash", str(path), "--json"]
    data, rc, err = _run_native_json(
        cmd,
        bin_path=bin_path,
        version=version,
        allowed_exit_codes=(0, 1),
        timeout=timeout,
    )
    if err is not None or data is None:
        return NativeBridgeResult(
            status="error",
            returncode=rc,
            binary=bin_path,
            version=version,
            error=err or "Unknown native SHA-256 bridge error",
        )
    sha = data.get("sha256")
    if not isinstance(sha, str) or not _SHA256_HEX_RE.match(sha.lower()):
        return NativeBridgeResult(
            status="error",
            returncode=rc,
            binary=bin_path,
            version=version,
            error=f"Native hash output missing valid 64-hex sha256: {sha!r}",
        )
    if rc == 1:
        return NativeBridgeResult(
            status="rejected",
            data=data,
            returncode=rc,
            binary=bin_path,
            version=version,
        )
    return NativeBridgeResult(
        status="ok",
        data=data,
        returncode=rc,
        binary=bin_path,
        version=version,
    )


def native_sha256_file(path: Path, *, timeout: float = 30.0) -> Optional[str]:
    """Compute SHA-256 of `path` using the formally verified Verus `sha256.rs` core.

    Returns `None` ONLY when no native binary is available. Raises `NativeBridgeError` on
    native crash, timeout, or invalid JSON output.
    """
    res = native_sha256_file_checked(path, timeout=timeout)
    if res.unavailable:
        return None
    if not res.ok or res.data is None:
        raise NativeBridgeError(res.error or f"Native hash failed (status={res.status})")
    return str(res.data["sha256"]).lower()


def native_review_checked(
    *,
    base: str = "HEAD~1",
    head: str = "HEAD",
    evidence_dir: Optional[Path] = None,
    cwd: Optional[Path] = None,
    timeout: float = 60.0,
    discovery_timeout: float = 3.0,
) -> NativeBridgeResult:
    """Run the formally verified Verus PR router (`verdict.rs`) with explicit 4-state reporting."""
    bin_path, version, disc_err, probe_notes = _discover_with_diagnostics(timeout=discovery_timeout)
    if disc_err is not None:
        return NativeBridgeResult(status="error", error=disc_err)
    if bin_path is None:
        return NativeBridgeResult(status="unavailable", error="; ".join(probe_notes))

    cmd = [str(bin_path), "review", "--base", base, "--head", head, "--json"]
    if evidence_dir is not None:
        cmd.extend(["--evidence-dir", str(evidence_dir)])
    data, rc, err = _run_native_json(
        cmd,
        bin_path=bin_path,
        version=version,
        allowed_exit_codes=(0, 1),
        cwd=cwd,
        timeout=timeout,
    )
    if err is not None or data is None:
        return NativeBridgeResult(
            status="error",
            returncode=rc,
            binary=bin_path,
            version=version,
            error=err or "Unknown native review bridge error",
        )
    if not isinstance(data.get("disposition"), str) or not isinstance(data.get("review_class"), str):
        return NativeBridgeResult(
            status="error",
            returncode=rc,
            binary=bin_path,
            version=version,
            error="Native review JSON missing required 'disposition' or 'review_class' fields",
        )
    return NativeBridgeResult(
        status="ok" if rc == 0 else "rejected",
        data=data,
        returncode=rc,
        binary=bin_path,
        version=version,
    )


def native_review(
    *,
    base: str = "HEAD~1",
    head: str = "HEAD",
    evidence_dir: Optional[Path] = None,
    cwd: Optional[Path] = None,
    timeout: float = 60.0,
) -> Optional[Dict[str, Any]]:
    """Run the formally verified Verus PR router (`verdict.rs`).

    Returns `None` ONLY when no native binary is available. Raises `NativeBridgeError` on
    native crash, timeout, or invalid JSON output.
    """
    res = native_review_checked(
        base=base,
        head=head,
        evidence_dir=evidence_dir,
        cwd=cwd,
        timeout=timeout,
    )
    if res.unavailable:
        return None
    if res.is_error:
        raise NativeBridgeError(res.error)
    return res.data


def native_diff_coverage_checked(
    *,
    coverage_path: Path,
    base: Optional[str] = None,
    diff_file: Optional[Path] = None,
    cwd: Optional[Path] = None,
    timeout: float = 60.0,
    discovery_timeout: float = 3.0,
) -> NativeBridgeResult:
    """Run the formally verified Verus branch diff-coverage intersection (`diff_cov.rs`)."""
    bin_path, version, disc_err, probe_notes = _discover_with_diagnostics(timeout=discovery_timeout)
    if disc_err is not None:
        return NativeBridgeResult(status="error", error=disc_err)
    if bin_path is None:
        return NativeBridgeResult(status="unavailable", error="; ".join(probe_notes))

    cmd = [str(bin_path), "diff-coverage", "--coverage", str(coverage_path), "--json"]
    if diff_file is not None:
        cmd.extend(["--diff-file", str(diff_file)])
    elif base is not None:
        cmd.extend(["--base", base])
    data, rc, err = _run_native_json(
        cmd,
        bin_path=bin_path,
        version=version,
        allowed_exit_codes=(0, 1),
        cwd=cwd,
        timeout=timeout,
    )
    if err is not None or data is None:
        return NativeBridgeResult(
            status="error",
            returncode=rc,
            binary=bin_path,
            version=version,
            error=err or "Unknown native diff-coverage bridge error",
        )
    passed = data.get("pass")
    if not isinstance(passed, bool):
        return NativeBridgeResult(
            status="error",
            returncode=rc,
            binary=bin_path,
            version=version,
            error="Native diff-coverage JSON missing boolean 'pass' field",
        )
    if (rc == 0 and not passed) or (rc == 1 and passed):
        return NativeBridgeResult(
            status="error",
            returncode=rc,
            binary=bin_path,
            version=version,
            error=f"Native diff-coverage exit code rc={rc} disagrees with pass={passed}",
        )
    return NativeBridgeResult(
        status="ok" if passed else "rejected",
        data=data,
        returncode=rc,
        binary=bin_path,
        version=version,
    )


def native_diff_coverage(
    *,
    coverage_path: Path,
    base: Optional[str] = None,
    diff_file: Optional[Path] = None,
    cwd: Optional[Path] = None,
    timeout: float = 60.0,
) -> Optional[Dict[str, Any]]:
    """Run the formally verified Verus branch diff-coverage intersection (`diff_cov.rs`).

    Returns `None` ONLY when no native binary is available. Raises `NativeBridgeError` on
    native crash, timeout, or invalid JSON output.
    """
    res = native_diff_coverage_checked(
        coverage_path=coverage_path,
        base=base,
        diff_file=diff_file,
        cwd=cwd,
        timeout=timeout,
    )
    if res.unavailable:
        return None
    if res.is_error:
        raise NativeBridgeError(res.error)
    return res.data
