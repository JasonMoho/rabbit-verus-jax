"""Repo and framework path resolution supporting both `verified-hep` monorepo and standalone repos."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

_PKG_DIR = Path(__file__).resolve().parent

MONOREPO_SUBDIRS: Dict[str, str] = {
    "scetlib": "engine/scetlib_verus_jax",
    "rabbit": "engine/fit",
    "narf": "engine/narf_verus",
    "guinea-pig": "engine/guinea_pig_verus",
    "egm_tnp": "engine/egm_tnp_verus_jax",
    "recoil": "engine/recoil_calibration_verus_jax",
}

STANDALONE_MARKERS: Dict[str, str] = {
    "scetlib": "scetlib_jax",
    "rabbit": "rabbit_jax",
    "narf": "narf_verus",
    "guinea-pig": "src/main.rs",
    "egm_tnp": "tnp_jax",
    "recoil": "recoil_cal",
}


def repo_root() -> Path:
    """Return the enclosing repository root whether `hepqual` is at `<repo>/hepqual` or `<repo>/tools/hepqual`."""
    parent = _PKG_DIR.parent
    if parent.name == "tools" and (parent.parent / ".git").exists():
        return parent.parent
    if parent.name == "tools" and any((parent.parent / m).exists() for m in STANDALONE_MARKERS.values()):
        return parent.parent
    return parent


def framework_root(framework: str) -> Optional[Path]:
    """Locate a framework's root directory in either the monorepo or a standalone checkout."""
    root = repo_root()
    mono = MONOREPO_SUBDIRS.get(framework)
    if mono and (root / mono).exists():
        return root / mono
    marker = STANDALONE_MARKERS.get(framework)
    if marker and (root / marker).exists():
        return root
    return None


def detect_standalone_framework(root: Optional[Path] = None) -> Optional[str]:
    """Return the framework name when `root` is a single-framework standalone repository, else None."""
    r = root or repo_root()
    # If monorepo engine subdirs exist, this is a multi-framework monorepo
    if any((r / sub).is_dir() for sub in MONOREPO_SUBDIRS.values()):
        return None
    for fw, marker in STANDALONE_MARKERS.items():
        if (r / marker).exists():
            return fw
    # General fallback for any future standalone framework: inspect policies/ directory
    pol_dir = _PKG_DIR / "policies"
    if pol_dir.is_dir():
        pols = sorted(p.stem for p in pol_dir.glob("*.json"))
        if len(pols) == 1:
            return pols[0]
    return None


def rabbit_python_root() -> Optional[Path]:
    """Locate the directory containing `rabbit_jax/` (monorepo `engine/fit/python` or standalone root)."""
    fw = framework_root("rabbit")
    if fw is None:
        return None
    if (fw / "python" / "rabbit_jax").is_dir():
        return fw / "python"
    if (fw / "rabbit_jax").is_dir():
        return fw
    return None
