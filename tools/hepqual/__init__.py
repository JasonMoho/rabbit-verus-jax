"""Backward-compatible `hepqual` namespace forwarding to canonical `verikon`."""

from __future__ import annotations

from verikon import (  # noqa: F401
    Case,
    CheckResult,
    Contract,
    FrameworkSpec,
    MissingArtifactError,
    Observation,
    System,
    Target,
    __version__,
)

__all__ = [
    "__version__",
    "Case",
    "CheckResult",
    "Contract",
    "FrameworkSpec",
    "MissingArtifactError",
    "Observation",
    "System",
    "Target",
]
