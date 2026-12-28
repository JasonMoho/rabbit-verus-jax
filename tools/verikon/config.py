"""Declarative `hepqual.toml` manifest and local-machine config loader (zero third-party deps, Python 3.10+)."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple


class ManifestError(ValueError):
    """Raised when `hepqual.toml` or `.hepqual.local.toml` has invalid syntax or unknown keys."""


_ALLOWED_TOP_KEYS = frozenset({"schema", "plugin", "domain", "targets", "frameworks", "remotes", "datasets"})
_ALLOWED_DOMAIN_KEYS = frozenset(
    {
        "name",
        "plugin",
        "conventions_label",
        "watched_extensions",
        "units",
        "extra_science_extensions",
        "extra_cut_units",
    }
)
_ALLOWED_FW_KEYS = frozenset(
    {
        "path",
        "title",
        "adapter",
        "checks",
        "backends",
        "ptx_paths",
        "build_cmd",
        "generate_cmd",
        "build_inputs",
        "tools",
        "docs_dir",
        "parity_file",
        "policy",
        "jax_init",
        "kernels_file",
        "ad_fuzz",
        "native_glob",
        "lean_cmd",
        "lean_dir",
        "max_lines",
        "ratchets",
        "profiles",
        "watched_extensions",
    }
)
KNOWN_BACKENDS = frozenset({"rust-cpu", "c-ffi", "jax-xla", "cuda-ptx", "lean4"})
_CHECK_ALIAS_TO_BACKEND: Dict[str, str] = {
    "proofs": "rust-cpu",
    "cpu": "rust-cpu",
    "rust-cpu": "rust-cpu",
    "abi": "c-ffi",
    "ffi": "c-ffi",
    "c-ffi": "c-ffi",
    "jax": "jax-xla",
    "jax-xla": "jax-xla",
    "cuda": "cuda-ptx",
    "cuda-ptx": "cuda-ptx",
    "lean": "lean4",
    "lean4": "lean4",
}
_ALLOWED_PROFILE_KEYS = frozenset(
    {
        "schema",
        "loader",
        "input",
        "input_sha256",
        "oracle",
        "oracle_sha256",
        "scenario",
        "target",
        "policy",
        "var_dtype",
    }
)
_ALLOWED_REMOTE_KEYS = frozenset(
    {
        "ssh_alias",
        "runner",
        "container",
        "binds",
        "env",
        "stage_dir",
        "allocation",
        "activate_cmd",
        "python",
        "target",
    }
)


def _parse_toml_fallback(text: str) -> Dict[str, Any]:
    """Strict minimal stdlib TOML parser for Python 3.10 when `tomllib` (3.11+) is absent.

    Supports tables, quoted keys, strings, booleans, ints, floats, and single- or multi-line
    string/scalar arrays. Rejects unclosed brackets or malformed lines rather than silently
    producing garbage values.
    """
    root: Dict[str, Any] = {}
    cur: Dict[str, Any] = root

    def _split_section(header: str) -> List[str]:
        parts: List[str] = []
        buf = ""
        in_q = False
        qch = ""
        for ch in header:
            if in_q:
                if ch == qch:
                    in_q = False
                else:
                    buf += ch
            elif ch in ('"', "'"):
                in_q = True
                qch = ch
            elif ch == ".":
                parts.append(buf.strip())
                buf = ""
            else:
                buf += ch
        if in_q:
            raise ManifestError(f"Unterminated quote in TOML header: [{header}]")
        if buf.strip():
            parts.append(buf.strip())
        return parts

    def _strip_comment(line: str) -> str:
        in_q = False
        qch = ""
        esc = False
        for i, ch in enumerate(line):
            if esc:
                esc = False
                continue
            if in_q:
                if ch == "\\" and qch == '"':
                    esc = True
                elif ch == qch:
                    in_q = False
            else:
                if ch in ('"', "'"):
                    in_q = True
                    qch = ch
                elif ch == "#":
                    return line[:i]
        return line

    def _bracket_balance(s: str) -> int:
        depth = 0
        in_q = False
        qch = ""
        esc = False
        for ch in s:
            if esc:
                esc = False
                continue
            if in_q:
                if ch == "\\" and qch == '"':
                    esc = True
                elif ch == qch:
                    in_q = False
            else:
                if ch in ('"', "'"):
                    in_q = True
                    qch = ch
                elif ch in "[{":
                    depth += 1
                elif ch in "]}":
                    depth -= 1
        return depth

    def _parse_val(raw: str, lineno: int) -> Any:
        s = raw.strip()
        if s == "true":
            return True
        if s == "false":
            return False
        if s.startswith("["):
            if not s.endswith("]"):
                raise ManifestError(f"Unclosed array value at line {lineno}: {s[:80]}")
            inner = s[1:-1].strip()
            if not inner:
                return []
            items = _split_top_level(inner, ",")
            out_l: List[Any] = []
            for item in items:
                if not item.strip():
                    continue
                out_l.append(_parse_val(item, lineno))
            return out_l
        if s.startswith("{"):
            # Simple inline table: { k = "v", k2 = "v2" }
            if not s.endswith("}"):
                raise ManifestError(f"Unclosed inline table at line {lineno}: {s[:80]}")
            inner = s[1:-1].strip()
            if not inner:
                return {}
            out_d: Dict[str, Any] = {}
            parts = _split_top_level(inner, ",")
            for item in parts:
                if not item.strip():
                    continue
                kv = _split_top_level(item, "=")
                if len(kv) != 2:
                    raise ManifestError(f"Invalid inline table entry at line {lineno}: {item}")
                ikey = _parse_key(kv[0], lineno)
                if ikey in out_d:
                    raise ManifestError(f"Duplicate key '{ikey}' in inline table at line {lineno}")
                out_d[ikey] = _parse_val(kv[1], lineno)
            return out_d
        if s.startswith("'") and s.endswith("'") and len(s) >= 2 and "'" not in s[1:-1]:
            # TOML literal string: no backslash escaping
            return s[1:-1]
        if s.startswith('"') and s.endswith('"') and len(s) >= 2:
            try:
                val = ast.literal_eval(s)
            except Exception as exc:
                raise ManifestError(f"Invalid TOML string at line {lineno}: {exc}") from exc
            if not isinstance(val, str):
                raise ManifestError(f"Expected string at line {lineno}")
            return val
        if re.fullmatch(r"[+-]?(?:0|[1-9](?:_?\d)*)", s):
            return int(s.replace("_", ""))
        if re.fullmatch(
            r"[+-]?(?:0|[1-9](?:_?\d)*)(?:\.\d(?:_?\d)*(?:[eE][+-]?\d(?:_?\d)*)?|[eE][+-]?\d(?:_?\d)*)",
            s,
        ):
            return float(s.replace("_", ""))
        raise ManifestError(f"Unsupported or malformed TOML value at line {lineno}: {s!r}")

    def _split_top_level(text_s: str, sep: str) -> List[str]:
        items: List[str] = []
        buf = ""
        depth = 0
        in_q = False
        qch = ""
        esc = False
        for ch in text_s:
            if esc:
                buf += ch
                esc = False
                continue
            if in_q:
                buf += ch
                if ch == "\\" and qch == '"':
                    esc = True
                elif ch == qch:
                    in_q = False
            else:
                if ch in ('"', "'"):
                    in_q = True
                    qch = ch
                    buf += ch
                elif ch in "[{":
                    depth += 1
                    buf += ch
                elif ch in "]}":
                    depth -= 1
                    buf += ch
                elif ch == sep and depth == 0:
                    items.append(buf)
                    buf = ""
                else:
                    buf += ch
        items.append(buf)
        return items

    def _parse_key(raw_k: str, lineno: int) -> str:
        key = raw_k.strip()
        if (key.startswith('"') and key.endswith('"')) or (key.startswith("'") and key.endswith("'")):
            try:
                return str(ast.literal_eval(key))
            except Exception as exc:
                raise ManifestError(f"Invalid quoted key at line {lineno}: {exc}") from exc
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
            raise ManifestError(f"Invalid TOML key at line {lineno}: {key!r}")
        return key

    raw_lines = text.splitlines()
    i = 0
    while i < len(raw_lines):
        lineno = i + 1
        line = _strip_comment(raw_lines[i]).strip()
        i += 1
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            if line.startswith("[["):
                raise ManifestError(f"TOML array-of-tables [[...]] is not supported at line {lineno}")
            keys = _split_section(line[1:-1].strip())
            if not keys:
                raise ManifestError(f"Empty TOML section header at line {lineno}")
            cur = root
            for k in keys:
                nxt = cur.setdefault(k, {})
                if not isinstance(nxt, dict):
                    raise ManifestError(f"Section {keys} collides with scalar key at line {lineno}")
                cur = nxt
            continue
        kv = _split_top_level(line, "=")
        if len(kv) < 2:
            raise ManifestError(f"Expected key = value at line {lineno}: {line!r}")
        k_raw = kv[0]
        v_raw = "=".join(kv[1:])
        key = _parse_key(k_raw, lineno)
        if key in cur:
            raise ManifestError(f"Duplicate TOML key '{key}' at line {lineno}")
        val_buf = v_raw.strip()
        while _bracket_balance(val_buf) > 0 and i < len(raw_lines):
            val_buf += " " + _strip_comment(raw_lines[i]).strip()
            i += 1
        cur[key] = _parse_val(val_buf, lineno)
    return root


def load_toml(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    try:
        import tomllib  # type: ignore[import-not-found]

        return tomllib.loads(text)
    except ImportError:
        return _parse_toml_fallback(text)


@dataclass(frozen=True)
class ProfileConfig:
    """Declarative, data-only real-workload profile in `hepqual.toml`."""

    name: str
    loader: str
    input: str
    input_sha256: str = ""
    oracle: str = ""
    oracle_sha256: str = ""
    scenario: str = "default.v1"
    target: str = "cpu"
    policy: str = ""
    var_dtype: str = "auto"


@dataclass(frozen=True)
class RemoteConfig:
    """User-owned machine-local remote runner definition (never read from untrusted repo files)."""

    name: str
    ssh_alias: str
    runner: str = "ssh-bare"  # "ssh-bare" | "ssh-container" | "plan-only"
    container: str = ""
    binds: Tuple[str, ...] = ()
    env: Dict[str, str] = field(default_factory=dict)
    stage_dir: str = "/tmp/hepqual_remote"
    allocation: str = "existing"  # e.g. "existing" or "CUDA_VISIBLE_DEVICES=1"
    activate_cmd: str = ""
    python: str = "python3"
    target: str = "gpu"


@dataclass(frozen=True)
class FrameworkConfig:
    name: str
    rel_path: str
    title: str
    adapter: str = ""
    backends: Tuple[str, ...] = ()
    ptx_paths: Tuple[str, ...] = ()
    build_cmd: str = ""
    generate_cmd: str = ""
    build_inputs: Tuple[str, ...] = ()
    tools: Tuple[str, ...] = ()
    docs_dir: str = "docs/verification"
    parity_file: str = ""
    policy: str = ""
    jax_init: str = ""
    kernels_file: str = ""
    ad_fuzz: bool = False
    native_glob: str = "*.dylib,*.so"
    lean_cmd: str = ""
    lean_dir: str = ""
    ratchets: Dict[str, int] = field(default_factory=dict)
    profiles: Dict[str, ProfileConfig] = field(default_factory=dict)

    def root_dir(self, repo: Path) -> Path:
        return (repo / self.rel_path).resolve()

    def resolved_ptx_paths(self, repo: Path) -> List[Path]:
        """Expand declared `ptx_paths` relative to the framework root (or repo root)."""
        found: List[Path] = []
        seen: set[Path] = set()
        bases = (self.root_dir(repo), repo.resolve())
        for raw in self.ptx_paths:
            matched_any = False
            for base in bases:
                if any(ch in raw for ch in "*?["):
                    for hit in sorted(base.glob(raw)):
                        rh = hit.resolve()
                        if rh not in seen:
                            seen.add(rh)
                            found.append(rh)
                            matched_any = True
                else:
                    cand = (base / raw).resolve()
                    if cand.exists():
                        if cand not in seen:
                            seen.add(cand)
                            found.append(cand)
                        matched_any = True
                if matched_any:
                    break
        return found

    def docs_path(self, repo: Path) -> Path:
        return (repo / self.docs_dir).resolve()

    def parity_path(self, repo: Path) -> Optional[Path]:
        return (repo / self.parity_file).resolve() if self.parity_file else None

    def policy_path(self, repo: Path) -> Optional[Path]:
        return (repo / self.policy).resolve() if self.policy else None

    def jax_init_path(self, repo: Path) -> Optional[Path]:
        return (self.root_dir(repo) / self.jax_init).resolve() if self.jax_init else None

    def kernels_path(self, repo: Path) -> Optional[Path]:
        return (self.root_dir(repo) / self.kernels_file).resolve() if self.kernels_file else None


@dataclass(frozen=True)
class DomainConfig:
    """Optional `[domain]` plugin declaration in `verikon.toml` / `hepqual.toml`."""

    name: str = ""
    plugin: str = ""
    conventions_label: str = ""
    extra_science_extensions: Tuple[str, ...] = ()
    extra_cut_units: Tuple[str, ...] = ()


@dataclass(frozen=True)
class RepoManifest:
    repo: Path
    source_file: Optional[Path]
    frameworks: Dict[str, FrameworkConfig]
    domain: Optional[DomainConfig] = None

    @property
    def is_standalone(self) -> bool:
        if len(self.frameworks) != 1:
            return False
        only = next(iter(self.frameworks.values()))
        return only.rel_path in (".", "")


@dataclass(frozen=True)
class LocalConfig:
    """User-owned machine-local dataset and remote runner bindings."""

    sources: Tuple[Path, ...] = ()
    datasets: Dict[str, str] = field(default_factory=dict)
    remotes: Dict[str, RemoteConfig] = field(default_factory=dict)


def validate_manifest_dict(data: Mapping[str, Any], source: str = "hepqual.toml") -> List[str]:
    """Validate `hepqual.toml` strictly; return list of error strings (empty means valid)."""
    errors: List[str] = []
    if not isinstance(data, Mapping):
        return [f"{source}: top-level document must be a TOML table"]
    unknown_top = sorted(set(data.keys()) - _ALLOWED_TOP_KEYS)
    if unknown_top:
        errors.append(f"{source}: unknown top-level key(s): {', '.join(unknown_top)}")
    if "remotes" in data:
        errors.append(
            f"{source}: [remotes] is forbidden in checked-in repo manifests; put remotes in ~/.config/hepqual/local.toml or gitignored .hepqual.local.toml"
        )
    if "datasets" in data:
        errors.append(
            f"{source}: [datasets] paths belong in local config (~/.config/hepqual/local.toml or .hepqual.local.toml), not checked-in hepqual.toml"
        )
    schema = data.get("schema", 1)
    if isinstance(schema, bool) or schema not in (1, 2):
        errors.append(f"{source}: unsupported schema={schema!r} (expected 1 or 2)")
    dom_table = data.get("domain")
    if dom_table is not None:
        if isinstance(dom_table, str):
            pass  # plain-English `domain = "hep"` top-level string
        elif not isinstance(dom_table, Mapping):
            errors.append(f"{source}: [domain] must be a table or string")
        else:
            unk_d = sorted(set(dom_table.keys()) - _ALLOWED_DOMAIN_KEYS)
            if unk_d:
                errors.append(f"{source}: [domain] has unknown key(s): {', '.join(unk_d)}")
            for sf in ("name", "plugin", "conventions_label"):
                if sf in dom_table and not isinstance(dom_table[sf], str):
                    errors.append(f"{source}: [domain].{sf} must be a string")
            for lf in ("extra_science_extensions", "extra_cut_units", "watched_extensions", "units"):
                if lf in dom_table:
                    lv = dom_table[lf]
                    if not isinstance(lv, list) or not all(isinstance(x, str) for x in lv):
                        errors.append(f"{source}: [domain].{lf} must be a list of strings")
    if "plugin" in data and not isinstance(data["plugin"], str):
        errors.append(f"{source}: top-level 'plugin' must be a string")

    section_specs: List[Tuple[str, str, Any]] = []
    if "targets" in data:
        section_specs.append(("targets", "target", data["targets"]))
    if "frameworks" in data:
        section_specs.append(("frameworks", "framework", data["frameworks"]))

    valid_tables: List[Tuple[str, str, Mapping[str, Any]]] = []
    for sec_plural, sec_singular, raw_tbl in section_specs:
        if not isinstance(raw_tbl, Mapping):
            errors.append(f"{source}: [{sec_plural}] must be a table")
            continue
        if raw_tbl:
            valid_tables.append((sec_plural, sec_singular, raw_tbl))

    if not valid_tables:
        errors.append(f"{source}: missing non-empty [targets.<name>] or [frameworks.<name>] section")
        return errors

    seen_names: Dict[str, str] = {}
    for sec_plural, sec_singular, fw_table in valid_tables:
        for fw_name, cfg in fw_table.items():
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", str(fw_name)):
                errors.append(
                    f"{source}: invalid {sec_singular} name {fw_name!r} (must match [A-Za-z0-9][A-Za-z0-9_-]*)"
                )
                continue
            prev_sec = seen_names.get(str(fw_name))
            if prev_sec is not None:
                errors.append(
                    f"{source}: duplicate {sec_singular} name {fw_name!r} declared in both [{prev_sec}] and [{sec_plural}]"
                )
                continue
            seen_names[str(fw_name)] = sec_plural
            if not isinstance(cfg, Mapping):
                errors.append(f"{source}: [{sec_plural}.{fw_name}] must be a table")
                continue
            unknown_fw = sorted(set(cfg.keys()) - _ALLOWED_FW_KEYS)
            if unknown_fw:
                errors.append(f"{source}: [{sec_plural}.{fw_name}] has unknown key(s): {', '.join(unknown_fw)}")
            for str_field in ("path", "title", "adapter", "build_cmd", "generate_cmd", "docs_dir", "lean_cmd", "lean_dir"):
                if str_field in cfg and not isinstance(cfg[str_field], str):
                    errors.append(f"{source}: [{sec_plural}.{fw_name}].{str_field} must be a string")
            for list_field in ("build_inputs", "tools", "backends", "checks", "ptx_paths", "watched_extensions"):
                if list_field in cfg:
                    lv = cfg[list_field]
                    if not isinstance(lv, list) or not all(isinstance(x, str) for x in lv):
                        errors.append(f"{source}: [{sec_plural}.{fw_name}].{list_field} must be a list of strings")
            for ck_field in ("backends", "checks"):
                if isinstance(cfg.get(ck_field), list):
                    bad_b = sorted(
                        {str(b) for b in cfg[ck_field] if isinstance(b, str) and b not in _CHECK_ALIAS_TO_BACKEND}
                    )
                    if bad_b:
                        label = "backend(s)" if ck_field == "backends" else "check(s)"
                        errors.append(
                            f"{source}: [{sec_plural}.{fw_name}].{ck_field} has unknown {label}: {', '.join(bad_b)} "
                            f"(allowed: {', '.join(sorted(_CHECK_ALIAS_TO_BACKEND))})"
                        )
            for lim_field in ("ratchets", "max_lines"):
                ratchets = cfg.get(lim_field)
                if ratchets is not None:
                    if not isinstance(ratchets, Mapping):
                        errors.append(f"{source}: [{sec_plural}.{fw_name}.{lim_field}] must be a table")
                    else:
                        for rk, rv in ratchets.items():
                            if isinstance(rv, bool) or not isinstance(rv, int) or rv <= 0:
                                errors.append(
                                    f"{source}: [{sec_plural}.{fw_name}.{lim_field}] '{rk}' must be a positive integer (got {rv!r})"
                                )
            profiles = cfg.get("profiles")
            if profiles is not None:
                if not isinstance(profiles, Mapping):
                    errors.append(f"{source}: [{sec_plural}.{fw_name}.profiles] must be a table")
                else:
                    for pname, pcfg in profiles.items():
                        if not isinstance(pcfg, Mapping):
                            errors.append(f"{source}: [{sec_plural}.{fw_name}.profiles.{pname}] must be a table")
                            continue
                        unk_p = sorted(set(pcfg.keys()) - _ALLOWED_PROFILE_KEYS)
                        if unk_p:
                            errors.append(
                                f"{source}: [{sec_plural}.{fw_name}.profiles.{pname}] has unknown key(s): {', '.join(unk_p)}"
                            )
                        if not pcfg.get("loader") or not pcfg.get("input"):
                            errors.append(
                                f"{source}: [{sec_plural}.{fw_name}.profiles.{pname}] requires 'loader' and 'input'"
                            )
    return errors


MANIFEST_FILENAMES: Tuple[str, ...] = ("verikon.toml", "hepqual.toml")


def find_manifest_file(start: Optional[Path] = None) -> Optional[Path]:
    """Walk upward from `start` (or CWD) looking for `verikon.toml` (preferred) or `hepqual.toml`."""
    cur = (start or Path.cwd()).resolve()
    if cur.is_file():
        cur = cur.parent
    for cand in (cur, *cur.parents):
        for fname in MANIFEST_FILENAMES:
            p = cand / fname
            if p.is_file():
                return p
        if (cand / ".git").exists():
            break
    return None


def load_manifest(repo: Optional[Path] = None, *, strict: bool = True) -> Optional[RepoManifest]:
    """Load `verikon.toml` or `hepqual.toml` from `repo` (or walk up from CWD). Returns None if absent.

    When `strict=True` (default), unknown/misspelled keys or invalid syntax raise `ManifestError`
    rather than being silently ignored.
    """
    if repo is not None:
        base = repo.resolve()
        mfile = None
        for fname in MANIFEST_FILENAMES:
            cand = base / fname
            if cand.is_file():
                mfile = cand
                break
        if mfile is None:
            return None
    else:
        mfile = find_manifest_file()
        if mfile is None:
            return None
        base = mfile.parent

    data = load_toml(mfile)
    if strict:
        errs = validate_manifest_dict(data, source=str(mfile))
        if errs:
            raise ManifestError("; ".join(errs))

    fw_table = {}
    if isinstance(data.get("frameworks"), dict):
        fw_table.update(data["frameworks"])
    if isinstance(data.get("targets"), dict):
        fw_table.update(data["targets"])
    if not fw_table:
        return None
    parsed: Dict[str, FrameworkConfig] = {}
    for name, cfg in fw_table.items():
        if not isinstance(cfg, dict):
            continue
        ratchets: Dict[str, int] = {}
        for rk_field in ("ratchets", "max_lines"):
            raw_r = cfg.get(rk_field)
            if isinstance(raw_r, dict):
                for k, v in raw_r.items():
                    ratchets[str(k)] = int(v)
        profiles_raw = cfg.get("profiles") or {}
        profiles: Dict[str, ProfileConfig] = {}
        if isinstance(profiles_raw, dict):
            for pname, pcfg in profiles_raw.items():
                if not isinstance(pcfg, dict):
                    continue
                profiles[str(pname)] = ProfileConfig(
                    name=str(pname),
                    loader=str(pcfg.get("loader", "")),
                    input=str(pcfg.get("input", "")),
                    input_sha256=str(pcfg.get("input_sha256", "")),
                    oracle=str(pcfg.get("oracle", "")),
                    oracle_sha256=str(pcfg.get("oracle_sha256", "")),
                    scenario=str(pcfg.get("scenario", "default.v1")),
                    target=str(pcfg.get("target", "cpu")),
                    policy=str(pcfg.get("policy", "")),
                    var_dtype=str(pcfg.get("var_dtype", "auto")),
                )
        bi_raw = cfg.get("build_inputs") or []
        tools_raw = cfg.get("tools") or []
        raw_checks = list(cfg.get("backends") or []) + list(cfg.get("checks") or [])
        norm_backends: List[str] = []
        for tok in raw_checks:
            mapped = _CHECK_ALIAS_TO_BACKEND.get(str(tok), str(tok))
            if mapped not in norm_backends:
                norm_backends.append(mapped)
        backends_raw = norm_backends
        ptx_raw = cfg.get("ptx_paths") or []
        parsed[str(name)] = FrameworkConfig(
            name=str(name),
            rel_path=str(cfg.get("path", ".")),
            title=str(cfg.get("title", name)),
            adapter=str(cfg.get("adapter", "")),
            backends=tuple(str(x) for x in backends_raw) if isinstance(backends_raw, (list, tuple)) else (),
            ptx_paths=tuple(str(x) for x in ptx_raw) if isinstance(ptx_raw, (list, tuple)) else (),
            build_cmd=str(cfg.get("build_cmd", "")),
            generate_cmd=str(cfg.get("generate_cmd", "")),
            build_inputs=tuple(str(x) for x in bi_raw) if isinstance(bi_raw, (list, tuple)) else (),
            tools=tuple(str(x) for x in tools_raw) if isinstance(tools_raw, (list, tuple)) else (),
            docs_dir=str(cfg.get("docs_dir", "docs/verification")),
            parity_file=str(cfg.get("parity_file", "")),
            policy=str(cfg.get("policy", "")),
            jax_init=str(cfg.get("jax_init", "")),
            kernels_file=str(cfg.get("kernels_file", "")),
            ad_fuzz=bool(cfg.get("ad_fuzz", False)),
            native_glob=str(cfg.get("native_glob", "*.dylib,*.so")),
            lean_cmd=str(cfg.get("lean_cmd", "")),
            lean_dir=str(cfg.get("lean_dir", "")),
            ratchets=ratchets,
            profiles=profiles,
        )
    dom_raw = data.get("domain")
    top_plugin = data.get("plugin")
    dom_cfg: Optional[DomainConfig] = None
    if isinstance(dom_raw, dict):
        exts = list(dom_raw.get("extra_science_extensions") or []) + list(dom_raw.get("watched_extensions") or [])
        units = list(dom_raw.get("extra_cut_units") or []) + list(dom_raw.get("units") or [])
        dom_cfg = DomainConfig(
            name=str(dom_raw.get("name", "")),
            plugin=str(dom_raw.get("plugin", "")),
            conventions_label=str(dom_raw.get("conventions_label", "")),
            extra_science_extensions=tuple(str(x) for x in exts),
            extra_cut_units=tuple(str(x) for x in units),
        )
    elif isinstance(top_plugin, str) and top_plugin.strip():
        pname = "generic" if top_plugin.strip() == "default" else top_plugin.strip()
        dom_cfg = DomainConfig(name=pname)
    elif isinstance(dom_raw, str) and dom_raw.strip():
        dom_cfg = DomainConfig(name=dom_raw.strip())
    return RepoManifest(repo=base, source_file=mfile, frameworks=parsed, domain=dom_cfg)


def load_local_config(repo: Optional[Path] = None, *, extra_file: Optional[Path] = None) -> LocalConfig:
    """Load user-owned local `[datasets]` and `[remotes.<name>]` bindings.

    Reads in precedence order (later overrides earlier):
      1. `~/.config/hepqual/local.toml` & `~/.config/hepqual/remotes.toml` (legacy)
      2. `~/.config/verikon/local.toml` (canonical)
      3. `<repo>/.hepqual.local.toml` & `<repo>/.verikon.local.toml` (ONLY if gitignored / untracked)
      4. `extra_file` if explicitly passed via CLI.
    """
    candidates: List[Path] = [
        Path.home() / ".config" / "hepqual" / "local.toml",
        Path.home() / ".config" / "hepqual" / "remotes.toml",
        Path.home() / ".config" / "verikon" / "local.toml",
    ]
    if repo is not None:
        import subprocess

        for local_name in (".hepqual.local.toml", ".verikon.local.toml"):
            local_repo = repo.resolve() / local_name
            if not local_repo.is_file():
                continue
            # Refuse tracked local config files to prevent untrusted PRs injecting remote commands.
            chk = subprocess.run(
                ["git", "-C", str(repo.resolve()), "ls-files", "--error-unmatch", local_name],
                capture_output=True,
                text=True,
                check=False,
            )
            if chk.returncode == 0:
                raise ManifestError(
                    f"{local_name} is tracked by git; remote/dataset configs must stay untracked and user-owned"
                )
            if chk.returncode != 1:
                raise ManifestError(
                    f"Could not verify git tracking status of {local_name} (git ls-files rc={chk.returncode}); refusing repo-local config"
                )
            candidates.append(local_repo)
    if extra_file is not None:
        candidates.append(extra_file.resolve())

    datasets: Dict[str, str] = {}
    remotes: Dict[str, RemoteConfig] = {}
    sources: List[Path] = []
    for p in candidates:
        if not p.is_file():
            continue
        data = load_toml(p)
        sources.append(p)
        ds = data.get("datasets")
        if isinstance(ds, dict):
            for k, v in ds.items():
                datasets[str(k)] = str(v)
        rems = data.get("remotes")
        if isinstance(rems, dict):
            for rname, rcfg in rems.items():
                if not isinstance(rcfg, dict):
                    continue
                unk = sorted(set(rcfg.keys()) - _ALLOWED_REMOTE_KEYS)
                if unk:
                    raise ManifestError(f"{p}: [remotes.{rname}] has unknown key(s): {', '.join(unk)}")
                ssh_alias = str(rcfg.get("ssh_alias", "")).strip()
                if not ssh_alias or ssh_alias.startswith("-") or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._@-]*", ssh_alias):
                    raise ManifestError(
                        f"{p}: [remotes.{rname}].ssh_alias must be a safe ssh host/alias (no leading '-' or shell chars; got {ssh_alias!r})"
                    )
                runner = str(rcfg.get("runner", "ssh-bare")).strip()
                if runner not in ("ssh-bare", "ssh-container", "plan-only"):
                    raise ManifestError(f"{p}: [remotes.{rname}].runner must be ssh-bare|ssh-container|plan-only")
                binds_raw = rcfg.get("binds") or []
                env_raw = rcfg.get("env") or {}
                if not isinstance(env_raw, dict):
                    raise ManifestError(f"{p}: [remotes.{rname}].env must be a table")
                for ek in env_raw:
                    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(ek)):
                        raise ManifestError(f"{p}: [remotes.{rname}].env has invalid shell variable name {ek!r}")
                alloc_str = str(rcfg.get("allocation", "existing")).strip()
                if alloc_str != "existing":
                    if "=" not in alloc_str:
                        raise ManifestError(f"{p}: [remotes.{rname}].allocation must be 'existing' or 'VAR=VALUE'")
                    ak, _ = alloc_str.split("=", 1)
                    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", ak.strip()):
                        raise ManifestError(f"{p}: [remotes.{rname}].allocation has invalid env key {ak!r}")
                remotes[str(rname)] = RemoteConfig(
                    name=str(rname),
                    ssh_alias=ssh_alias,
                    runner=runner,
                    container=str(rcfg.get("container", "")),
                    binds=tuple(str(b) for b in binds_raw) if isinstance(binds_raw, (list, tuple)) else (),
                    env={str(k): str(v) for k, v in env_raw.items()},
                    stage_dir=str(rcfg.get("stage_dir", "/tmp/hepqual_remote")),
                    allocation=alloc_str,
                    activate_cmd=str(rcfg.get("activate_cmd", "")),
                    python=str(rcfg.get("python", "python3")),
                    target=str(rcfg.get("target", "gpu")),
                )
    return LocalConfig(sources=tuple(sources), datasets=datasets, remotes=remotes)
