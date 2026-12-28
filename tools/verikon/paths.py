"""Repo and framework path resolution supporting `hepqual.toml`, monorepo, standalone repos, and pip-installed CLI."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

from .config import FrameworkConfig, RepoManifest, find_manifest_file, load_manifest

_PKG_DIR = Path(__file__).resolve().parent

MONOREPO_SUBDIRS: Dict[str, str] = {
    "scetlib": "engine/scetlib_verus_jax",
    "rabbit": "engine/fit",
    "narf": "engine/narf_verus",
    "guinea-pig": "engine/guinea_pig_verus",
    "egm_tnp": "engine/egm_tnp_verus_jax",
    "recoil": "engine/recoil_calibration_verus_jax",
    "nnlojet": "engine/nnlojet_verus",
}

STANDALONE_MARKERS: Dict[str, str] = {
    "scetlib": "scetlib_jax",
    "rabbit": "rabbit_jax",
    "narf": "narf_verus",
    "guinea-pig": "src/main.rs",
    "egm_tnp": "tnp_jax",
    "recoil": "recoil_cal",
    "nnlojet": "nnlojet_verus",
}


def repo_root() -> Path:
    """Return the active repository root.

    Resolution order:
    1. Enclosing `hepqual.toml` from current working directory (supports pip-installed `hepqual` in any repo).
    2. Vendored package parent (`<repo>/hepqual` or `<repo>/tools/hepqual`).
    """
    mfile = find_manifest_file(Path.cwd())
    if mfile is not None:
        return mfile.parent
    parent = _PKG_DIR.parent
    if parent.name == "tools" and (
        (parent.parent / ".git").exists()
        or (parent.parent / "verikon.toml").is_file()
        or (parent.parent / "hepqual.toml").is_file()
        or any((parent.parent / m).exists() for m in STANDALONE_MARKERS.values())
    ):
        return parent.parent
    return parent


def active_manifest(root: Optional[Path] = None) -> Optional[RepoManifest]:
    return load_manifest(root or repo_root())


def framework_config(framework: str, root: Optional[Path] = None) -> Optional[FrameworkConfig]:
    m = active_manifest(root)
    if m is not None and framework in m.frameworks:
        return m.frameworks[framework]
    return None


def framework_subdirs(root: Optional[Path] = None) -> Dict[str, str]:
    """Return mapping `{framework: rel_path}` from `hepqual.toml` if present, else `MONOREPO_SUBDIRS`."""
    m = active_manifest(root)
    if m is not None:
        return {k: cfg.rel_path for k, cfg in m.frameworks.items()}
    return dict(MONOREPO_SUBDIRS)


def framework_root(framework: str, root: Optional[Path] = None) -> Optional[Path]:
    """Locate a framework's root directory via `hepqual.toml`, monorepo subdirs, or standalone markers."""
    r = root or repo_root()
    cfg = framework_config(framework, r)
    if cfg is not None:
        cand = cfg.root_dir(r)
        if cand.exists():
            return cand
    mono = MONOREPO_SUBDIRS.get(framework)
    if mono and (r / mono).exists():
        return r / mono
    marker = STANDALONE_MARKERS.get(framework)
    if marker and (r / marker).exists():
        return r
    return None


def detect_standalone_framework(root: Optional[Path] = None) -> Optional[str]:
    """Return the framework name when `root` is a single-framework standalone repository, else None."""
    r = root or repo_root()
    m = load_manifest(r)
    if m is not None:
        if m.is_standalone:
            return next(iter(m.frameworks.keys()))
        if len(m.frameworks) > 1:
            return None
    if any((r / sub).is_dir() for sub in MONOREPO_SUBDIRS.values()):
        return None
    for fw, marker in STANDALONE_MARKERS.items():
        if (r / marker).exists():
            return fw
    pol_dir = _PKG_DIR / "policies"
    if pol_dir.is_dir():
        pols = sorted(p.stem for p in pol_dir.glob("*.json"))
        if len(pols) == 1:
            return pols[0]
    return None


def rabbit_python_root(root: Optional[Path] = None) -> Optional[Path]:
    """Locate the directory containing `rabbit_jax/` (monorepo `engine/fit/python` or standalone root)."""
    fw = framework_root("rabbit", root=root)
    if fw is None:
        return None
    if (fw / "python" / "rabbit_jax").is_dir():
        return fw / "python"
    if (fw / "rabbit_jax").is_dir():
        return fw
    return None
