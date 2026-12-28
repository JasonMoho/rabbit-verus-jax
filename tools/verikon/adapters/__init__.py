"""Pluggable framework adapter discovery for `hepqual` (manifest-driven, fail-closed)."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

from ..contracts import FrameworkSpec
from ..paths import active_manifest, framework_root, repo_root

_BUILTIN_ADAPTERS: Dict[str, Tuple[str, str]] = {
    "scetlib": ("verikon.adapters.scetlib", "ScetlibSpec"),
    "rabbit": ("verikon.adapters.rabbit", "RabbitSpec"),
    "narf": ("verikon.adapters.narf", "NarfSpec"),
    "guinea-pig": ("verikon.adapters.guinea_pig", "GuineaPigSpec"),
    "egm_tnp": ("verikon.adapters.egm_tnp", "EgmTnpSpec"),
    "recoil": ("verikon.adapters.recoil", "RecoilSpec"),
    "nnlojet": ("verikon.adapters.nnlojet", "NnlojetSpec"),
    "wremnants": ("verikon.adapters.wremnants", "WremnantsSpec"),
}


def _import_adapter_spec(spec_str: str, repo: Path, fw_dir: Optional[Path]) -> FrameworkSpec:
    if ":" not in spec_str:
        raise ImportError(f"Adapter spec must be 'module.path:ClassName', got {spec_str!r}")
    mod_path, cls_name = spec_str.split(":", 1)
    for cand in (fw_dir, repo):
        if cand is not None and cand.is_dir():
            s = str(cand)
            if s not in sys.path:
                sys.path.insert(0, s)
    mod = importlib.import_module(mod_path)
    cls = getattr(mod, cls_name)
    return cls()


def load_adapters_checked(
    repo: Optional[Path] = None,
) -> Tuple[Dict[str, FrameworkSpec], Dict[str, str]]:
    """Load declared adapters from `hepqual.toml` (or built-ins if no manifest), returning `(adapters, errors)`.

    Never silently drops a broken adapter: any import or instantiation failure is captured in
    `errors[framework]` so `doctor`, `check`, and `run` fail closed.
    """
    r = (repo or repo_root()).resolve()
    manifest = active_manifest(r)
    adapters: Dict[str, FrameworkSpec] = {}
    errors: Dict[str, str] = {}

    if manifest is not None:
        for fw, cfg in manifest.frameworks.items():
            fw_dir = framework_root(fw, root=r)
            if cfg.adapter:
                try:
                    adapters[fw] = _import_adapter_spec(cfg.adapter, r, fw_dir)
                except Exception as exc:
                    errors[fw] = f"Failed to load adapter '{cfg.adapter}': {type(exc).__name__}: {exc}"
            elif fw in _BUILTIN_ADAPTERS:
                mod_name, cls_name = _BUILTIN_ADAPTERS[fw]
                try:
                    mod = importlib.import_module(mod_name)
                    adapters[fw] = getattr(mod, cls_name)()
                except Exception as exc:
                    errors[fw] = f"Failed to load built-in adapter '{mod_name}:{cls_name}': {type(exc).__name__}: {exc}"
            else:
                errors[fw] = (
                    f"Framework '{fw}' in hepqual.toml has no 'adapter = \"module:Class\"' entry and is not a built-in framework"
                )
        return adapters, errors

    for fw, (mod_name, cls_name) in _BUILTIN_ADAPTERS.items():
        try:
            mod = importlib.import_module(mod_name)
            adapters[fw] = getattr(mod, cls_name)()
        except Exception as exc:
            errors[fw] = f"{type(exc).__name__}: {exc}"
    return adapters, errors


def load_adapters(repo: Optional[Path] = None, *, strict: bool = False) -> Dict[str, FrameworkSpec]:
    """Load framework adapters; raise `ImportError` on any broken declared adapter when `strict=True`."""
    adapters, errors = load_adapters_checked(repo=repo)
    if strict and errors:
        detail = "; ".join(f"{k}: {v}" for k, v in sorted(errors.items()))
        raise ImportError(f"One or more declared hepqual adapters failed to load: {detail}")
    return adapters
