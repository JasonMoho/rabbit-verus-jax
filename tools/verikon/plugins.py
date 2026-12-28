"""Domain plugin registry and loader for Verikon (`verikon.plugins`).

Verikon's verification, qualification, structural-performance, typed-cut, and PR-routing core
is domain-neutral. Domain-specific vocabulary, trust-boundary wording, symbol glossaries,
selection-cut units, and data/config file extensions live in plugins:

  1. Built-in plugins shipped with Verikon: `generic`, `hep`, `genetics`.
  2. External Python packages via `importlib.metadata` entry points in group `"verikon.plugins"`.
  3. Repo-local custom plugins via `[domain]` in `verikon.toml` (`plugin = "pkg.mod:PLUGIN"`).
"""

from __future__ import annotations

import importlib
import importlib.metadata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple


class DomainPluginError(ValueError):
    """Raised when a configured Verikon domain plugin cannot be found or validated."""


@dataclass(frozen=True)
class VerikonDomainPlugin:
    """Declarative domain extension consumed by Verikon docs, review routing, and cut checks."""

    domain_id: str
    display_name: str
    conventions_label: str
    science_config_extensions: Tuple[str, ...] = ()
    cut_units: Tuple[str, ...] = ()
    symbol_glossary: Mapping[str, Tuple[str, str]] = None  # type: ignore[assignment]
    protected_patterns: Tuple[str, ...] = ()
    description: str = ""
    source: str = "builtin"
    extra_guards: Optional[Callable[[Path, Sequence[str]], List[Any]]] = None

    def __post_init__(self) -> None:
        if self.symbol_glossary is None:
            object.__setattr__(self, "symbol_glossary", {})

    def to_dict(self) -> Dict[str, Any]:
        return {
            "domain_id": self.domain_id,
            "display_name": self.display_name,
            "conventions_label": self.conventions_label,
            "science_config_extensions": list(self.science_config_extensions),
            "cut_units": list(self.cut_units),
            "symbol_glossary_count": len(self.symbol_glossary),
            "protected_patterns": list(self.protected_patterns),
            "has_extra_guards": callable(self.extra_guards),
            "description": self.description,
            "source": self.source,
        }


def _hep_domain_guards(root: Path, targets: Sequence[str], *, max_update_mode_branches: int = 2) -> List[Any]:
    """HEP-specific structural AST guard (SCETlib single-writer `plan.mode` & `need_muf_poly` invariants)."""
    import ast
    from .contracts import CheckResult
    from .paths import framework_root

    if "scetlib" not in targets:
        return []
    sr = framework_root("scetlib", root=root)
    if sr is None:
        return []
    sh_path = sr / "scetlib_jax" / "_sharding.py"
    cr_path = sr / "scetlib_jax" / "cache_reader.py"
    if not (sh_path.is_file() and cr_path.is_file()):
        return []

    violations: List[str] = []
    sh_tree = ast.parse(sh_path.read_text(encoding="utf-8"), filename=str(sh_path))
    update_mode_checks = 0
    for node in sh_tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "update_sharded_muf_cells":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Compare) and isinstance(sub.left, ast.Attribute):
                    if isinstance(sub.left.value, ast.Name) and sub.left.value.id == "plan" and sub.left.attr == "mode":
                        update_mode_checks += 1
    if update_mode_checks > max_update_mode_branches:
        violations.append(
            f"update_sharded_muf_cells has {update_mode_checks} plan.mode branches (limit: {max_update_mode_branches})"
        )
    cr_tree = ast.parse(cr_path.read_text(encoding="utf-8"), filename=str(cr_path))
    for node in cr_tree.body:
        for sub in ast.walk(node):
            if isinstance(sub, ast.ExceptHandler):
                for st in ast.walk(sub):
                    if isinstance(st, ast.Assign):
                        for tgt in st.targets:
                            if isinstance(tgt, ast.Name) and tgt.id == "need_muf_poly":
                                violations.append(
                                    f"cache_reader.py:{st.lineno} silently mutates need_muf_poly inside an except handler!"
                                )
    metrics = {"scetlib_update_mode_branches": update_mode_checks}
    if violations:
        return [CheckResult("hep_scetlib_one_writer", "FAIL", "; ".join(violations), metrics)]
    return [CheckResult("hep_scetlib_one_writer", "PASS", f"SCETlib one-writer AST clean (plan.mode branches={update_mode_checks})", metrics)]


def _genetics_domain_guards(root: Path, targets: Sequence[str]) -> List[Any]:
    """Statistical genetics hygiene guard: forbid binary LD/genotype blobs inside verified Rust source trees."""
    from .contracts import CheckResult
    from .paths import framework_root

    forbidden_exts = (".vprsld", ".vprseig", ".bgen", ".pgen", ".bed")
    hits: List[str] = []
    for fw in targets:
        fdir = framework_root(fw, root=root)
        if fdir is None:
            continue
        src_dir = fdir / "src"
        if not src_dir.is_dir():
            continue
        for p in sorted(src_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in forbidden_exts:
                hits.append(str(p.relative_to(root)))
    if hits:
        return [
            CheckResult(
                "genetics_binary_hygiene",
                "FAIL",
                f"Binary genotype/LD artifact(s) found inside Rust src/: {', '.join(hits[:5])}",
                {"hits": hits},
            )
        ]
    return [CheckResult("genetics_binary_hygiene", "PASS", "No binary genotype/LD blobs inside verified Rust src/")]


GENERIC_PLUGIN = VerikonDomainPlugin(
    domain_id="generic",
    display_name="Scientific Computing (Generic)",
    conventions_label="Domain model conventions vs. papers, CLI wrappers, and plotting/diagnostics.",
    science_config_extensions=(".yaml", ".yml", ".json", ".toml", ".npz", ".h5", ".hdf5", ".parquet", ".csv", ".tsv"),
    cut_units=("dimensionless", "count", "fraction", "ratio", "s", "ms"),
    symbol_glossary={},
    protected_patterns=("verikon.toml", "qualification/"),
    description="Default domain-neutral Verikon plugin with zero discipline-specific assumptions.",
    source="builtin",
)

HEP_PLUGIN = VerikonDomainPlugin(
    domain_id="hep",
    display_name="High-Energy Physics (HEP)",
    conventions_label="Physics model conventions vs. papers, CLI wrappers, and plotting/diagnostics.",
    science_config_extensions=(".root", ".hdf5", ".h5", ".onnx", ".tflite", ".dat", ".cmssw"),
    cut_units=("GeV", "MeV", "TeV", "rad", "cm", "mm", "fb", "pb", "dimensionless"),
    symbol_glossary={
        "pt": ("transverse momentum", "GeV"),
        "eta": ("pseudorapidity", "rad"),
        "phi": ("azimuthal angle", "rad"),
        "mw": ("W boson mass", "GeV"),
        "mz": ("Z boson mass", "GeV"),
        "qt": ("boson transverse momentum", "GeV"),
        "bt": ("impact parameter", "GeV^-1"),
        "alphas": ("strong coupling constant", "dimensionless"),
    },
    protected_patterns=("hepqual/", "hepqual.toml", "verikon.toml"),
    description="High-energy physics plugin for CMS/LHC reconstruction, fitting, and theory frameworks.",
    source="builtin",
    extra_guards=_hep_domain_guards,
)

GENETICS_PLUGIN = VerikonDomainPlugin(
    domain_id="genetics",
    display_name="Statistical Genetics & Genomics",
    conventions_label="Statistical genetics model & GWAS/LD conventions vs. papers, CLI wrappers, and plotting/diagnostics.",
    science_config_extensions=(".bed", ".bim", ".fam", ".vprsld", ".vprseig", ".gwas", ".vcf", ".pgen", ".pvar", ".psam", ".bgen"),
    cut_units=("MAF", "bp", "kb", "Mb", "cM", "h2", "zscore", "pvalue", "OR", "beta", "SE", "R2", "count", "dimensionless"),
    symbol_glossary={
        "h2": ("SNP heritability", "dimensionless"),
        "maf": ("minor allele frequency", "dimensionless"),
        "ld_r2": ("linkage disequilibrium squared correlation", "dimensionless"),
        "pgs_r2": ("polygenic score held-out R^2", "dimensionless"),
        "n_eff": ("effective GWAS sample size", "count"),
        "beta": ("per-allele marginal effect size", "beta"),
        "se": ("standard error of marginal effect size", "SE"),
    },
    protected_patterns=("verikon.toml", "hepqual.toml", "qualification/"),
    description="Statistical genetics plugin for GWAS QC, LD reference panels (.vprsld/.vprseig/PLINK), and PRS ensembles.",
    source="builtin",
    extra_guards=_genetics_domain_guards,
)

_BUILTIN_PLUGINS: Dict[str, VerikonDomainPlugin] = {
    GENERIC_PLUGIN.domain_id: GENERIC_PLUGIN,
    HEP_PLUGIN.domain_id: HEP_PLUGIN,
    GENETICS_PLUGIN.domain_id: GENETICS_PLUGIN,
}


def _coerce_plugin(obj: Any, *, source: str) -> VerikonDomainPlugin:
    if callable(obj) and not isinstance(obj, VerikonDomainPlugin):
        obj = obj()
    if not isinstance(obj, VerikonDomainPlugin):
        raise DomainPluginError(
            f"Plugin loaded from {source!r} must be a VerikonDomainPlugin instance (got {type(obj).__name__})"
        )
    if obj.source != source and source != "builtin":
        return replace(obj, source=source)
    return obj


def discover_domain_plugins() -> Dict[str, VerikonDomainPlugin]:
    """Return all built-in + installed entry-point (`verikon.plugins`) domain plugins."""
    found: Dict[str, VerikonDomainPlugin] = dict(_BUILTIN_PLUGINS)
    try:
        eps = importlib.metadata.entry_points()
        group_eps = eps.select(group="verikon.plugins") if hasattr(eps, "select") else eps.get("verikon.plugins", [])
    except Exception:
        group_eps = []
    for ep in group_eps:
        if ep.name in _BUILTIN_PLUGINS:
            continue
        try:
            loaded = _coerce_plugin(ep.load(), source=f"entry_point:{ep.name}")
            found[loaded.domain_id] = loaded
        except Exception:
            # Do not crash discovery of unrelated plugins; explicit loading fails closed.
            continue
    return found


def load_domain_plugin(
    name_or_ref: str,
    *,
    conventions_label: Optional[str] = None,
    extra_science_extensions: Sequence[str] = (),
    extra_cut_units: Sequence[str] = (),
) -> VerikonDomainPlugin:
    """Resolve a domain plugin by registered id (e.g. 'genetics') or 'module.path:Object' ref."""
    ref = (name_or_ref or "").strip()
    if not ref:
        raise DomainPluginError("Domain plugin name/reference must be non-empty")

    plugins = discover_domain_plugins()
    if ref in plugins:
        base = plugins[ref]
    elif ":" in ref:
        mod_name, attr_name = ref.split(":", 1)
        try:
            mod = importlib.import_module(mod_name.strip())
            obj = getattr(mod, attr_name.strip())
        except Exception as exc:
            raise DomainPluginError(f"Failed to import Verikon domain plugin {ref!r}: {exc}") from exc
        base = _coerce_plugin(obj, source=f"manifest:{ref}")
    else:
        avail = ", ".join(sorted(plugins))
        raise DomainPluginError(f"Unknown Verikon domain plugin {ref!r} (available: {avail}; or pass 'module:Object')")

    if conventions_label or extra_science_extensions or extra_cut_units:
        merged_exts = tuple(dict.fromkeys([*base.science_config_extensions, *(str(e) for e in extra_science_extensions)]))
        merged_units = tuple(dict.fromkeys([*base.cut_units, *(str(u) for u in extra_cut_units)]))
        base = replace(
            base,
            conventions_label=conventions_label or base.conventions_label,
            science_config_extensions=merged_exts,
            cut_units=merged_units,
        )
    return base


def resolve_repo_plugin(repo_or_dir: Optional[Path] = None) -> Tuple[VerikonDomainPlugin, str]:
    """Resolve the active `(VerikonDomainPlugin, cli_brand)` for a repository directory.

    Defaults:
      - Explicit `[domain]` in `verikon.toml` or `hepqual.toml` -> configured plugin.
      - `verikon.toml` with no `[domain]` -> `generic` plugin, brand `"verikon"`.
      - Legacy `hepqual.toml` with no `[domain]` -> `hep` plugin, brand `"hepqual"` (100% backward-compatible).
      - No manifest found -> `generic` plugin, brand `"verikon"`.
    """
    from .config import find_manifest_file, load_manifest

    mfile = find_manifest_file(repo_or_dir)
    if mfile is None:
        return GENERIC_PLUGIN, "verikon"
    brand = "verikon" if mfile.name == "verikon.toml" else "hepqual"
    try:
        manifest = load_manifest(mfile.parent, strict=False)
    except Exception:
        manifest = None
    if manifest is None:
        return (GENERIC_PLUGIN if brand == "verikon" else HEP_PLUGIN), brand

    dom = getattr(manifest, "domain", None)
    if dom is not None and (dom.plugin or dom.name):
        ref = dom.plugin or dom.name
        plugin = load_domain_plugin(
            ref,
            conventions_label=dom.conventions_label or None,
            extra_science_extensions=dom.extra_science_extensions,
            extra_cut_units=dom.extra_cut_units,
        )
        return plugin, brand

    return (GENERIC_PLUGIN if brand == "verikon" else HEP_PLUGIN), brand
