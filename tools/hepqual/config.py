"""Declarative `hepqual.toml` manifest loader (zero third-party dependencies, Python 3.10+)."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _parse_toml_fallback(text: str) -> Dict[str, Any]:
    """Minimal stdlib TOML parser for `hepqual.toml` when `tomllib` (Python 3.11+) is absent."""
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

    def _parse_val(raw: str) -> Any:
        s = raw.strip()
        if s == "true":
            return True
        if s == "false":
            return False
        if s.startswith("[") and s.endswith("]"):
            inner = s[1:-1].strip()
            if not inner:
                return []
            return ast.literal_eval(s)
        if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
            return ast.literal_eval(s)
        if re.fullmatch(r"-?\d+", s):
            return int(s)
        if re.fullmatch(r"-?\d+\.\d+(?:[eE][+-]?\d+)?", s):
            return float(s)
        return s

    for raw_line in text.splitlines():
        line = _strip_comment(raw_line).strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            keys = _split_section(line[1:-1].strip())
            cur = root
            for k in keys:
                nxt = cur.setdefault(k, {})
                assert isinstance(nxt, dict)
                cur = nxt
            continue
        if "=" in line:
            k_raw, v_raw = line.split("=", 1)
            key = k_raw.strip()
            if (key.startswith('"') and key.endswith('"')) or (key.startswith("'") and key.endswith("'")):
                key = ast.literal_eval(key)
            cur[key] = _parse_val(v_raw)
    return root


def load_toml(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    try:
        import tomllib  # type: ignore[import-not-found]

        return tomllib.loads(text)
    except ImportError:
        return _parse_toml_fallback(text)


@dataclass(frozen=True)
class FrameworkConfig:
    name: str
    rel_path: str
    title: str
    build_cmd: str = ""
    docs_dir: str = "docs/verification"
    parity_file: str = ""
    policy: str = ""
    jax_init: str = ""
    kernels_file: str = ""
    ad_fuzz: bool = False
    native_glob: str = "*.dylib,*.so"
    ratchets: Dict[str, int] = field(default_factory=dict)

    def root_dir(self, repo: Path) -> Path:
        return (repo / self.rel_path).resolve()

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
class RepoManifest:
    repo: Path
    source_file: Optional[Path]
    frameworks: Dict[str, FrameworkConfig]

    @property
    def is_standalone(self) -> bool:
        if len(self.frameworks) != 1:
            return False
        only = next(iter(self.frameworks.values()))
        return only.rel_path in (".", "")


def find_manifest_file(start: Optional[Path] = None) -> Optional[Path]:
    """Walk upward from `start` (or CWD) looking for `hepqual.toml`."""
    cur = (start or Path.cwd()).resolve()
    if cur.is_file():
        cur = cur.parent
    for cand in (cur, *cur.parents):
        p = cand / "hepqual.toml"
        if p.is_file():
            return p
        if (cand / ".git").exists():
            break
    return None


def load_manifest(repo: Optional[Path] = None) -> Optional[RepoManifest]:
    """Load `hepqual.toml` from `repo` (or walk up from CWD). Returns None if absent."""
    if repo is not None:
        mfile = repo.resolve() / "hepqual.toml"
        if not mfile.is_file():
            return None
        base = repo.resolve()
    else:
        mfile = find_manifest_file()
        if mfile is None:
            return None
        base = mfile.parent

    data = load_toml(mfile)
    fw_table = data.get("frameworks") or {}
    if not isinstance(fw_table, dict) or not fw_table:
        return None
    parsed: Dict[str, FrameworkConfig] = {}
    for name, cfg in fw_table.items():
        if not isinstance(cfg, dict):
            continue
        ratchets_raw = cfg.get("ratchets") or {}
        ratchets = {str(k): int(v) for k, v in ratchets_raw.items()} if isinstance(ratchets_raw, dict) else {}
        parsed[str(name)] = FrameworkConfig(
            name=str(name),
            rel_path=str(cfg.get("path", ".")),
            title=str(cfg.get("title", name)),
            build_cmd=str(cfg.get("build_cmd", "")),
            docs_dir=str(cfg.get("docs_dir", "docs/verification")),
            parity_file=str(cfg.get("parity_file", "")),
            policy=str(cfg.get("policy", "")),
            jax_init=str(cfg.get("jax_init", "")),
            kernels_file=str(cfg.get("kernels_file", "")),
            ad_fuzz=bool(cfg.get("ad_fuzz", False)),
            native_glob=str(cfg.get("native_glob", "*.dylib,*.so")),
            ratchets=ratchets,
        )
    return RepoManifest(repo=base, source_file=mfile, frameworks=parsed)
