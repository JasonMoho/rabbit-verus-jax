"""Verikon — domain-neutral formal verification, qualification, and PR-governance harness.

Canonical public package for Verikon (`verikon` CLI + `verikon.toml` + pluggable domain
extensions via `verikon.plugins`). Shares a single source of truth with the backward-compatible
`hepqual` shim so all classes (`CheckResult`, `Contract`, `FrameworkSpec`, etc.) preserve
exact identity across both namespaces.
"""

from __future__ import annotations

from .contracts import (
    Case,
    CheckResult,
    Contract,
    FrameworkSpec,
    MissingArtifactError,
    Observation,
    System,
    Target,
)
from .plugins import (
    DomainPluginError,
    GENERIC_PLUGIN,
    GENETICS_PLUGIN,
    HEP_PLUGIN,
    VerikonDomainPlugin,
    discover_domain_plugins,
    load_domain_plugin,
    resolve_repo_plugin,
)

__version__ = "1.1.1"

__all__ = [
    "__version__",
    "Case",
    "CheckResult",
    "Contract",
    "DomainPluginError",
    "FrameworkSpec",
    "GENERIC_PLUGIN",
    "GENETICS_PLUGIN",
    "HEP_PLUGIN",
    "MissingArtifactError",
    "Observation",
    "System",
    "Target",
    "VerikonDomainPlugin",
    "discover_domain_plugins",
    "load_domain_plugin",
    "resolve_repo_plugin",
]
