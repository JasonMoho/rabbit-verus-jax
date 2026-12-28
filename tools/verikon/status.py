"""One-screen repository inspection (`python -m hepqual status`) for humans opening an existing repo."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .audit import audit_directory, summarize_audit
from .guards import check_waivers
from .lean_check import resolve_lean_dir, scan_lean_tree
from .paths import active_manifest, detect_standalone_framework, framework_config, framework_root, repo_root


def _load_perf_policy_summary(fw: str, cfg: Any, root: Path) -> Tuple[str, Dict[str, float]]:
    """Read `(workload, structural_max)` from policy JSON using pure stdlib (zero numpy)."""
    p: Optional[Path] = None
    if cfg is not None and cfg.policy:
        p = cfg.policy_path(root)
    if p is None:
        p = Path(__file__).resolve().parent / "policies" / f"{fw}.json"
    if not p.is_file():
        return f"{fw}.default.v1", {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        workload = str(raw.get("workload", f"{fw}.default.v1"))
        smax = {str(k): float(v) for k, v in (raw.get("structural_max") or {}).items()}
        return workload, smax
    except Exception:
        return f"{fw}.default.v1", {}


def _verus_audit_summary(fw_dir: Path) -> Optional[Dict[str, Any]]:
    try:
        aud = audit_directory(fw_dir, collect_witnesses=False)
        return summarize_audit(aud)
    except Exception:
        return None


def _native_status(fw: str, fw_dir: Path, native_glob: Optional[str] = None) -> str:
    import sys

    if native_glob == "":
        return "pure JAX + Verus-emitted kernels"
    if native_glob:
        libext = "dylib" if sys.platform == "darwin" else ("dll" if sys.platform == "win32" else "so")
        for raw_pat in [p.strip() for p in native_glob.split(",") if p.strip()]:
            pat = raw_pat.replace("{libext}", libext)
            if "/" in pat:
                if any(ch in pat for ch in "*?["):
                    hits = sorted(fw_dir.glob(pat))
                    if hits and hits[0].is_file():
                        return f"built ({hits[0].relative_to(fw_dir)})"
                elif (fw_dir / pat).is_file():
                    return f"built ({pat})"
            else:
                hits = list(fw_dir.rglob(pat))
                if hits:
                    return f"built ({hits[0].name})"
        return "not built (run verus build)"
    if fw == "rabbit":
        return "pure JAX + Verus-emitted kernels"
    if fw == "guinea-pig":
        return "built" if (fw_dir / "target" / "guinea").is_file() else "not built (run build.sh)"
    libs = list(fw_dir.rglob("*.dylib")) + list(fw_dir.rglob("*.so"))
    return f"built ({libs[0].name})" if libs else "not built (run verus/build.sh)"


def collect_repo_status(framework: str = "all") -> Dict[str, Any]:
    """Collect a concise, read-only health & assurance summary of the current repository."""
    root = repo_root()
    manifest = active_manifest(root)
    standalone = detect_standalone_framework(root)
    if standalone is not None:
        names = [standalone] if framework in ("all", standalone) else [framework]
    elif manifest is not None and framework == "all":
        names = list(manifest.frameworks.keys())
    elif framework != "all":
        names = [framework]
    else:
        try:
            from .adapters import load_adapters
            names = list(load_adapters().keys())
        except Exception:
            names = []

    waiver_chk = check_waivers()
    rows: List[Dict[str, Any]] = []
    lean_scan_cache: Dict[Path, Dict[str, Any]] = {}
    unique_lean_summaries: Dict[str, Dict[str, Any]] = {}
    lean_dir_users: Dict[str, List[str]] = {}
    for fw in names:
        fw_dir = framework_root(fw, root=root)
        if fw_dir is None:
            continue
        cfg = framework_config(fw, root=root)
        aud = _verus_audit_summary(fw_dir)
        pol_workload, pol_smax = _load_perf_policy_summary(fw, cfg, root)
        slug = "guinea_pig" if fw == "guinea-pig" else fw
        if cfg is not None:
            docs_dir = cfg.docs_path(root)
            parity_file = cfg.parity_path(root) or (docs_dir / "parity.json")
            native_glob: Optional[str] = cfg.native_glob
        else:
            docs_dir = (root / "docs" / "verification") if standalone else (root / "docs" / "verification" / slug)
            parity_file = docs_dir / "parity.json"
            native_glob = None
        parity_summary = ""
        if parity_file.is_file():
            try:
                parity_summary = str(json.loads(parity_file.read_text(encoding="utf-8")).get("summary", ""))
            except Exception:
                pass

        lean_summary: Optional[Dict[str, Any]] = None
        lean_key: Optional[str] = None
        if cfg is not None and cfg.lean_dir:
            l_dir = resolve_lean_dir(root, fw_dir, cfg.lean_dir)
            if l_dir is None or not l_dir.exists():
                lean_key = str((root / cfg.lean_dir).resolve())
                lean_summary = {
                    "configured": True,
                    "lean_dir": cfg.lean_dir,
                    "resolved_dir": lean_key,
                    "theorems": 0,
                    "files": 0,
                    "sorry_count": 0,
                    "admit_count": 0,
                    "custom_axiom_count": 0,
                    "status": "FAIL",
                }
                unique_lean_summaries[lean_key] = lean_summary
            else:
                resolved_l = l_dir.resolve()
                lean_key = str(resolved_l)
                if resolved_l not in lean_scan_cache:
                    lean_scan_cache[resolved_l] = scan_lean_tree(resolved_l)
                sc = lean_scan_cache[resolved_l]
                lean_summary = {
                    "configured": True,
                    "lean_dir": cfg.lean_dir,
                    "resolved_dir": lean_key,
                    "theorems": int(sc["theorems"]),
                    "files": int(sc["files"]),
                    "sorry_count": int(sc["sorry_count"]),
                    "admit_count": int(sc["admit_count"]),
                    "custom_axiom_count": int(sc["custom_axiom_count"]),
                    "status": "PASS" if sc["clean"] else "FAIL",
                }
                unique_lean_summaries[lean_key] = lean_summary
            lean_dir_users.setdefault(lean_key, []).append(fw)

        esc_counts = aud.get("escape_counts", {}) if aud else {}
        proof_bypasses = sum(int(v) for k, v in esc_counts.items() if k != "unsafe_in_verus") if aud else None
        rows.append({
            "framework": fw,
            "path": "." if fw_dir == root else str(fw_dir.relative_to(root)),
            "backends": list(cfg.backends) if cfg is not None else [],
            "verus_verified_sloc": int(aud.get("sloc_in_verus", 0)) if aud else None,
            "verus_total_sloc": int(aud.get("sloc_total", 0)) if aud else None,
            "verus_pct": float(aud.get("verus_pct", 0.0)) if aud else None,
            "proof_escapes": proof_bypasses,
            "unsafe_in_verus": int(esc_counts.get("unsafe_in_verus", 0)) if aud else 0,
            "lean": lean_summary,
            "native_artifact": _native_status(fw, fw_dir, native_glob),
            "policy_workload": pol_workload,
            "policy_structural_max": dict(pol_smax),
            "docs_guide": str((docs_dir / "README.md").relative_to(root)) if (docs_dir / "README.md").is_file() else "",
            "trust_guide": str((docs_dir / "TRUST.md").relative_to(root)) if (docs_dir / "TRUST.md").is_file() else "",
            "parity_snapshot": parity_summary,
        })

    # Annotate shared lean_dir rows so per-target display clearly notes deduplicated sharing
    for row in rows:
        lr = row.get("lean")
        if isinstance(lr, dict):
            lk = str(lr.get("resolved_dir") or lr.get("lean_dir") or "")
            users = lean_dir_users.get(lk, [])
            if len(users) > 1:
                lr["shared_with"] = [u for u in users if u != row["framework"]]

    repo_lean: Optional[Dict[str, Any]] = None
    if unique_lean_summaries:
        vals = list(unique_lean_summaries.values())
        all_ok = all(v["status"] == "PASS" for v in vals)
        repo_lean = {
            "theorems": sum(int(v["theorems"]) for v in vals),
            "files": sum(int(v["files"]) for v in vals),
            "sorry_count": sum(int(v["sorry_count"]) for v in vals),
            "admit_count": sum(int(v["admit_count"]) for v in vals),
            "custom_axiom_count": sum(int(v["custom_axiom_count"]) for v in vals),
            "unique_dirs": len(unique_lean_summaries),
            "status": "PASS" if all_ok else "FAIL",
        }

    return {
        "schema": 1,
        "repo": str(root.name),
        "mode": f"standalone:{standalone}" if standalone else "monorepo",
        "manifest": str(manifest.source_file.name) if manifest and manifest.source_file else "",
        "waivers": waiver_chk.to_dict(),
        "lean": repo_lean,
        "frameworks": rows,
    }


def render_status_text(status: Dict[str, Any], *, brand: str = "hepqual") -> str:
    manifest_note = f" · {status['manifest']}" if status.get("manifest") else ""
    lines: List[str] = [
        f"=== {brand} status ({status['repo']} · {status['mode']}{manifest_note}) ===",
        f"Waivers: [{status['waivers']['verdict']}] {status['waivers']['detail']}",
    ]
    top_lean = status.get("lean")
    if isinstance(top_lean, dict):
        if top_lean.get("status") == "PASS":
            lines.append(
                f"Lean 4:  {top_lean['theorems']} theorems, {top_lean['sorry_count']} sorry ({top_lean['files']} files)"
            )
        else:
            lines.append(
                f"Lean 4:  [FAIL] {top_lean['theorems']} theorems, {top_lean['sorry_count']} sorry, "
                f"{top_lean.get('admit_count', 0)} admit, {top_lean.get('custom_axiom_count', 0)} custom axiom"
            )
    lines.append("")
    for r in status["frameworks"]:
        if r["verus_verified_sloc"] is not None:
            u_note = f", {r['unsafe_in_verus']} FFI unsafe" if r.get("unsafe_in_verus") else ""
            v_str = f"{r['verus_verified_sloc']:,}/{r['verus_total_sloc']:,} Rust SLOC ({r['verus_pct']}%), {r['proof_escapes']} proof bypasses{u_note}"
        else:
            v_str = "verus_audit unavailable"
        lines.append(f"[{r['framework']}] ({r['path']})")
        if r.get("backends"):
            lines.append(f"  Backends:     {', '.join(r['backends'])}")
        lines.append(f"  Verus proofs: {v_str}")
        if isinstance(r.get("lean"), dict):
            lr = r["lean"]
            shared_note = f" (shared: {lr['lean_dir']})" if lr.get("shared_with") else ""
            lines.append(
                f"  Lean 4:       {lr['theorems']} theorems, {lr['sorry_count']} sorry ({lr['files']} files){shared_note} [{lr['status']}]"
            )
        lines.append(f"  Native core:  {r['native_artifact']}")
        if r["policy_structural_max"]:
            caps = ", ".join(f"{k}<={v}" for k, v in sorted(r["policy_structural_max"].items()))
            lines.append(f"  Work budgets: {caps} ({r['policy_workload']})")
        if r["parity_snapshot"]:
            lines.append(f"  Parity note:  {r['parity_snapshot']}")
        if r["docs_guide"] or r["trust_guide"]:
            lines.append(f"  Read first:   {r['docs_guide']}  ·  {r['trust_guide']}")
    lines.extend([
        "",
        f"Inspect a formula:  python -m {brand} explain <name>",
        f"Run all PR gates:   python -m {brand} check",
    ])
    return "\n".join(lines)
