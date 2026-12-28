"""Immutable real-workload profile resolution for `hepqual` (data-only manifests + local dataset maps).

Checked-in `hepqual.toml` declares *what* a real workload is (logical dataset ID, expected
SHA-256 digest, oracle ID, scenario, target, policy). User-owned local config
(`~/.config/hepqual/local.toml` or gitignored `.hepqual.local.toml`) maps logical dataset IDs
to local filesystem paths on each workstation or cluster.

Missing datasets or hash mismatches fail closed—never silently falling back to synthetic data.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from .config import ProfileConfig, load_local_config, load_manifest
from .paths import repo_root


class ProfileMissingError(FileNotFoundError):
    """Raised when a profile's dataset or oracle is unmapped or absent on the current host."""


class ProfileHashMismatchError(ValueError):
    """Raised when a resolved dataset or oracle fails its declared SHA-256 integrity check."""


@dataclass(frozen=True)
class ResolvedProfile:
    framework: str
    name: str
    loader: str
    input_id: str
    input_path: Path
    input_sha256: str
    oracle_id: str
    oracle_path: Optional[Path]
    oracle_sha256: str
    scenario: str
    target: str
    policy_path: Optional[Path]
    var_dtype: str = "auto"

    def workload_payload(self) -> Dict[str, Any]:
        """Content-based workload identity (excludes host-specific filesystem paths)."""
        return {
            "framework": self.framework,
            "profile": self.name,
            "loader": self.loader,
            "input_id": self.input_id,
            "input_sha256": self.input_sha256,
            "oracle_id": self.oracle_id,
            "oracle_sha256": self.oracle_sha256,
            "scenario": self.scenario,
            "var_dtype": self.var_dtype,
        }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_logical_path(logical_id: str, datasets: Dict[str, str], repo: Path) -> Optional[Path]:
    if logical_id in datasets:
        p = Path(datasets[logical_id]).expanduser()
        return p.resolve() if p.is_file() else None
    # Allow repo-relative fixtures for small checked-in profiles
    rel = (repo / logical_id).resolve()
    if rel.is_file():
        return rel
    return None


def resolve_profile(
    framework: str,
    profile_name: str,
    *,
    repo: Optional[Path] = None,
    local_config_file: Optional[Path] = None,
    verify_hashes: bool = True,
) -> ResolvedProfile:
    """Resolve and verify a declarative `[frameworks.<fw>.profiles.<name>]` entry."""
    r = (repo or repo_root()).resolve()
    manifest = load_manifest(r, strict=True)
    if manifest is None or framework not in manifest.frameworks:
        raise KeyError(f"Framework '{framework}' not found in hepqual.toml under {r}")
    fcfg = manifest.frameworks[framework]
    if profile_name not in fcfg.profiles:
        avail = ", ".join(sorted(fcfg.profiles)) or "(none)"
        raise KeyError(f"Profile '{profile_name}' not declared for '{framework}' (available: {avail})")

    pcfg: ProfileConfig = fcfg.profiles[profile_name]
    local_cfg = load_local_config(r, extra_file=local_config_file)

    in_path = _resolve_logical_path(pcfg.input, local_cfg.datasets, r)
    if in_path is None:
        raise ProfileMissingError(
            f"Profile '{framework}:{profile_name}' input '{pcfg.input}' is not mapped in ~/.config/hepqual/local.toml "
            f"or .hepqual.local.toml [datasets] (or file does not exist)"
        )

    actual_in_sha = _sha256_file(in_path) if verify_hashes else (pcfg.input_sha256 or "unverified")
    if verify_hashes and pcfg.input_sha256 and actual_in_sha != pcfg.input_sha256:
        raise ProfileHashMismatchError(
            f"Input '{pcfg.input}' sha256 mismatch: expected {pcfg.input_sha256}, got {actual_in_sha}"
        )

    oracle_path: Optional[Path] = None
    actual_oracle_sha = ""
    if pcfg.oracle:
        oracle_path = _resolve_logical_path(pcfg.oracle, local_cfg.datasets, r)
        if oracle_path is None:
            raise ProfileMissingError(
                f"Profile '{framework}:{profile_name}' oracle '{pcfg.oracle}' is not mapped in [datasets]"
            )
        actual_oracle_sha = _sha256_file(oracle_path) if verify_hashes else (pcfg.oracle_sha256 or "")
        if verify_hashes and pcfg.oracle_sha256 and actual_oracle_sha != pcfg.oracle_sha256:
            raise ProfileHashMismatchError(
                f"Oracle '{pcfg.oracle}' sha256 mismatch: expected {pcfg.oracle_sha256}, got {actual_oracle_sha}"
            )

    pol_path = (r / pcfg.policy).resolve() if pcfg.policy else fcfg.policy_path(r)
    return ResolvedProfile(
        framework=framework,
        name=profile_name,
        loader=pcfg.loader,
        input_id=pcfg.input,
        input_path=in_path,
        input_sha256=actual_in_sha,
        oracle_id=pcfg.oracle,
        oracle_path=oracle_path,
        oracle_sha256=actual_oracle_sha,
        scenario=pcfg.scenario,
        target=pcfg.target,
        policy_path=pol_path,
        var_dtype=pcfg.var_dtype,
    )
